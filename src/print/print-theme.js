const PAPER_THEME = Object.freeze({
  paper: '#faf9f3',
  ink: '#252521',
  paperRGB: [250, 249, 243],
  inkRGB: [37, 37, 33],
  mesh: [185, 69, 46],
});
const LIGHT_THEME = Object.freeze({
  paper: '#141619',
  ink: '#efede5',
  paperRGB: [20, 22, 25],
  inkRGB: [239, 237, 229],
  mesh: [218, 151, 105],
});
export const printTheme = (light) => (light ? LIGHT_THEME : PAPER_THEME);
