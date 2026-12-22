import { printTheme } from './print-theme.js';
const PNG_WIDTH = 4096;

// Share the same print coordinates across the Canvas fallback and PNG.
// Keep each path small for browsers with a limited path buffer.
export function paintPrint(ctx, dots, radius, segments, displayWidth, light, colors) {
  const { width, height } = ctx.canvas;
  const theme = printTheme(light);
  ctx.fillStyle = theme.paper;
  ctx.fillRect(0, 0, width, height);
  if (segments?.length) {
    ctx.beginPath();
    for (let i = 0; i < segments.length; i += 4) {
      ctx.moveTo(segments[i] * width, segments[i + 1] * height);
      ctx.lineTo(segments[i + 2] * width, segments[i + 3] * height);
    }
    ctx.strokeStyle = `rgba(${theme.mesh.join(',')},0.38)`;
    ctx.lineWidth = (0.55 * width) / Math.max(1, displayWidth);
    ctx.stroke();
  }
  const r = radius * width;
  ctx.fillStyle = theme.ink;
  const batch = colors ? 3 : 3 * 2048;
  for (let start = 0; start < dots.length; start += batch) {
    const end = Math.min(start + batch, dots.length);
    ctx.beginPath();
    if (colors) ctx.fillStyle = `rgb(${colors[start]},${colors[start + 1]},${colors[start + 2]})`;
    for (let i = start; i < end; i += 3) {
      const x = dots[i] * width,
        y = dots[i + 1] * height;
      ctx.moveTo(x + r, y);
      ctx.arc(x, y, r, 0, 2 * Math.PI);
    }
    ctx.fill();
  }
}

// A fresh sheet makes export independent of the screen and device pixel ratio.
export async function pngPrint(...args) {
  const sheet = document.createElement('canvas');
  sheet.width = PNG_WIDTH;
  sheet.height = (PNG_WIDTH * 3) / 4;
  try {
    const ctx = sheet.getContext('2d', { alpha: false });
    if (!ctx) throw Error('No canvas');
    paintPrint(ctx, ...args);
    const blob = await new Promise((resolve) => sheet.toBlob(resolve, 'image/png'));
    if (!blob) throw Error('PNG encoding failed');
    return blob;
  } finally {
    sheet.width = sheet.height = 0;
  }
}

export function printName(name, format) {
  // Local file names and device names stay out of exported metadata.
  const slug = (name ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '');
  return 'bluenoise-' + (slug || 'print') + '.' + format;
}

// Four decimals keep the error below a thousandth of a pixel at 16k.
const unit = (value) => Math.round(value * 1e4) / 1e4;

// Vector circles retain the solver's equal-mark radius at any zoom or print size.
export function svgPrint(
  dots,
  radius,
  segments = null,
  displayWidth = 1600,
  light = false,
  colors = null
) {
  const theme = printTheme(light);
  const width = 1600,
    height = 1200,
    r = unit(radius * width);
  const parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1200" viewBox="0 0 1600 1200">',
    `<title>Bluenoise print</title><rect width="1600" height="1200" fill="${theme.paper}"/>`,
  ];
  if (segments?.length) {
    const path = [];
    for (let i = 0; i < segments.length; i += 4)
      path.push(
        `M${unit(segments[i] * width)},${unit(segments[i + 1] * height)}L${unit(segments[i + 2] * width)},${unit(segments[i + 3] * height)}`
      );
    parts.push(
      `<path d="${path.join('')}" fill="none" stroke="rgb(${theme.mesh.join(',')})" stroke-opacity="0.38" stroke-width="${(0.55 * width) / Math.max(1, displayWidth)}"/>`
    );
  }
  parts.push(`<g fill="${theme.ink}">`);
  for (let i = 0; i < dots.length; i += 3)
    parts.push(
      `<circle${colors ? ` fill="rgb(${colors[i]},${colors[i + 1]},${colors[i + 2]})"` : ''} cx="${unit(dots[i] * width)}" cy="${unit(dots[i + 1] * height)}" r="${r}"/>`
    );
  parts.push('</g></svg>');
  return parts.join('\n');
}
