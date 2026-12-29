// Two columns of 縦書き. The hour is on the right, the minute on the left.

export const command = "bash tick.sh";
export const refreshFrequency = 60000;

// Switch at :00 independently of the widget's data refresh.
export const init = (dispatch) => {
  const arm = () => {
    const wait = 60000 - Date.now() % 60000;
    setTimeout(() => { dispatch({type: 'MINUTE', minute: minuteKey()}); arm(); }, wait);
  };
  arm();
};

const minuteKey = () => new Date().toTimeString().slice(0, 5);

export const initialState = {lines: {}, minute: minuteKey()};

export const updateState = (event, previous) => {
  if (event.type === 'MINUTE') return {...previous, minute: event.minute};
  try {
    return {...previous, lines: JSON.parse(event.output).lines};
  } catch {
    return previous;
  }
};

const PITCH = 33;
const RIGHT_INSET = 6;      // from the screen's right edge, so it lands on the margin on any display
const HOUR_TOP = 130;
const MINUTE_TOP = 198;

export const className = `
  top: 0;
  right: ${RIGHT_INSET}px;
  width: ${2 * PITCH}px;
  font-family: "Hiragino Mincho ProN", "Noto Serif JP", serif;
  font-size: 28px;
  line-height: ${PITCH}px;
  letter-spacing: 0.22em;
  font-weight: 300;
  color: #b3b1ae;
`;

// Each column is pinned to the right edge on its own, so the hour's column
// never moves when the minute's changes. In vertical text line-height is the
// column width and letter-spacing the distance between glyphs; margin-inline
// is the pause before and after a glyph along the column.
const COLUMN = {position: 'absolute', writingMode: 'vertical-rl', textOrientation: 'mixed', whiteSpace: 'nowrap'};
const HOUR = {...COLUMN, right: 0, top: HOUR_TOP};
const MINUTE = {...COLUMN, right: PITCH, top: MINUTE_TOP};
const LIT = {
  fontWeight: 900,
  color: '#000',
  fontSize: 33,
  letterSpacing: '0.10em',
  marginInline: '0.40em',
};

// The numeral is one run, so it carries one pause before and one after.
const glyphs = (text, [from, to]) => [
  text.slice(0, from),
  <b key="numeral" style={LIT}>{text.slice(from, to)}</b>,
  text.slice(to),
];

export const render = ({lines, minute}) => {
  // clockd writes in time order, including across midnight.
  const passage = lines[minute] || Object.values(lines).at(-1);
  if (!passage) return null;
  return (
    <div>
      <div style={HOUR}>{glyphs(passage.right, passage.spans[0])}</div>
      <div style={MINUTE}>{glyphs(passage.left, passage.spans[1])}</div>
    </div>
  );
};
