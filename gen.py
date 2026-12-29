"""One two-column Japanese passage that carries a given time.

One sentence in two columns: the hour's numeral sits in the first, which ends
on 、, and the minute's in the second, which closes the sentence. Each column
is the language model's own prose under sequential Monte Carlo: it fits its
column, carries its numeral once, and shows no other number. The prompt never
names the time: it is the date and a few consecutive sentences of one work
from the seed corpus, drawn afresh each time, which the passage continues.
"""
import asyncio, datetime, gc, json, math, random, sys
from pathlib import Path
import mlx.core as mx
from llamppl import CachedCausalLM, LMContext, Model, smc_standard
from llamppl.distributions import Bernoulli
from llamppl.util import logsumexp
from corpus.build import NUMERAL, is_kana, is_kanji

MODEL = "LiquidAI/LFM2.5-1.2B-JP-202606-MLX-4bit"
PARTICLES = 32
TRIES = 3                # runs before the minute is given up
TEMP = 0.8
CAP = 20                 # glyphs per column before its closer
WAIT = (2, 6)            # tokens of prose before a numeral, drawn per particle and column
LEAN = 5                 # with this much room left, the proposal leans toward closing the column
SEEDS = Path(__file__).with_name("corpus") / "corpus.txt"   # built by corpus/build.py
SEED_SENTENCES = 2       # consecutive sentences of one work that open the passage
TIME_COUNTERS = "時分秒"        # a numeral followed by one of these reads as a clock
CLOSERS = ("、", "。！？")      # what ends each column: the hour's clause, then the sentence

KD = "零一二三四五六七八九"
def numeral(n):
    if n < 10: return KD[n]
    tens, ones = divmod(n, 10)
    return (KD[tens] if tens > 1 else "") + "十" + (KD[ones] if ones else "")

# 令和 began 1 May 2019; that year is 元年.
def era_date(d):
    y = d.year - 2018
    return f"令和{'元' if y == 1 else numeral(y)}年{numeral(d.month)}月{numeral(d.day)}日"

def is_boundary(c): return is_kana(c) or c in "、。！？…・〜　"
def japanese(s): return bool(s) and all(is_boundary(c) or is_kanji(c) for c in s)

class ColumnMasks:
    """Allowed tokens by remaining space, before and after the numeral."""
    def __init__(self, lm, prose, col):
        stops = set("".join(CLOSERS[col:]))
        body = {i: v for i, v in prose.items() if stops.isdisjoint(v)}
        counters = lm.token_mask(i for i, v in body.items() if v[0] in TIME_COUNTERS)
        # The model's closers are single glyphs, allowed even at the cap.
        endings = set(CLOSERS[col])
        self.close_ids = [i for i, v in prose.items() if v in endings]
        self.close = lm.token_mask(self.close_ids)
        self.before = [lm.token_mask(i for i, v in body.items() if len(v) <= r) for r in range(CAP + 1)]
        self.after = [m | self.close for m in self.before]
        self.immediate = [m - counters for m in self.after]

class Passage(Model):
    """The hour's column then the minute's, one per step."""
    def __init__(self, clock, prompt, targets):
        super().__init__()
        self.clock, self.targets = clock, targets
        self.context = LMContext(clock.lm, prompt, temp=TEMP)
        self.columns = []

    def immutable_properties(self):
        return {"clock"}

    async def step(self):
        col = len(self.columns)
        masks = self.clock.masks[col]
        target = self.targets[col]
        wait = self.context.token_count + random.randint(*WAIT)
        column = ""
        while True:
            room, placed = CAP - len(column), target in column
            if placed and column[-1] in CLOSERS[col]: break
            if not placed and self.context.token_count >= wait and is_boundary(column[-1]):
                for tid in self.clock.lm.tokenizer.encode(target, add_special_tokens=False):
                    await self.observe(self.context.next_token(), tid)
                    if self.finished: return
                column += target
                continue
            if placed:
                mask = masks.immediate[room] if column.endswith(target) else masks.after[room]
                if room <= LEAN:
                    # Proposes closing at least once per slot left; the importance weight keeps the model's odds the target.
                    p = math.exp(logsumexp(self.context.next_token_logprobs[masks.close_ids]))
                    proposal = Bernoulli(max(min(p, 1.0), 1 / (room + 1)))
                    await self.sample(self.context.mask_dist(masks.close), proposal=proposal)
            else:
                mask = masks.before[room - len(target)]   # keeps room for the numeral
            await self.observe(self.context.mask_dist(mask), True)
            if self.finished: return
            token = await self.sample(self.context.next_token())
            column += self.clock.lm.str_vocab[token.token_id]
        self.columns.append(column)
        if col:
            self.finish()
            self.final_weight = self.weight     # the last resample equalizes `weight`

class Clock:
    """The loaded model, its vocabulary masks, and the seed corpus, built once."""
    def __init__(self):
        # Give particles doing extra mask or numeral work 100 µs to join the same GPU batch.
        lm = self.lm = CachedCausalLM.from_pretrained(MODEL, backend="mlx", timeout=0.0001)
        prose = {i: v for i, v in enumerate(lm.str_vocab) if japanese(v) and NUMERAL.isdisjoint(v)}
        self.masks = [ColumnMasks(lm, prose, col) for col in range(len(CLOSERS))]
        self.works = [w.splitlines() for w in SEEDS.read_text(encoding="utf-8").split("\n\n")]

    def prompt(self, when):
        work = random.choice(self.works)
        i = random.randrange(len(work) - SEED_SENTENCES + 1)
        return f"以下は、{era_date(when)}を描いた小説の一節である。\n\n" + "".join(work[i:i + SEED_SENTENCES])

    async def generate(self, when):
        """The passage for `when`, or None if no particle survived."""
        hour, minute = numeral(when.hour % 12 or 12), numeral(when.minute)
        for _ in range(TRIES):
            particles = await smc_standard(Passage(self, self.prompt(when), (hour, minute)), PARTICLES)
            self.lm.clear_cache()
            # MLX backend rows and their chunks reference each other. Release those
            # cycles before returning their buffers to the OS for the idle minute.
            gc.collect(1)
            mx.clear_cache()
            done = [p for p in particles if len(p.columns) == 2]
            if not done: continue
            cols = max(done, key=lambda p: p.final_weight).columns
            spans = [[col.index(t), col.index(t) + len(t)] for col, t in zip(cols, (hour, minute))]
            return {"time": when.strftime("%H:%M"), "right": cols[0], "left": cols[1], "spans": spans}
        return None

if __name__ == "__main__":
    now = datetime.datetime.now()
    if len(sys.argv) > 1:                                  # gen.py HH:MM, for looking at a time that is not now
        h, m = map(int, sys.argv[1].split(":"))
        now = now.replace(hour=h, minute=m)
    print(json.dumps(asyncio.run(Clock().generate(now)), ensure_ascii=False, indent=1))
