import { paintPrint } from './print-export.js';
import { printTheme } from './print-theme.js';
const PAPER = [250 / 255, 249 / 255, 243 / 255];
const MESH = [185 / 255, 69 / 255, 46 / 255, 0.38];

// Fractional minification changes the filter phase across the page. At
// 1600 -> 1556, for example, the dots soften in stripes every 35 pixels.
// Use the nearest whole number of samples per display axis. A 2x buffer
// lets even a bilinear compositor average every sample of a small print.
export function printBufferSize(rect, ratio, preferredWidth, maxWidth) {
  // Snap both edges independently, as the compositor does. The rounded
  // width alone can miss a pixel when the sheet is centered.
  const span = (a, b) => Math.round(b * ratio) - Math.round(a * ratio);
  const w = span(rect.left, rect.right);
  const h = span(rect.top, rect.bottom);
  // Detached canvases used for offline proofs have no display pixel grid.
  if (!(w > 0 && h > 0)) {
    const width = Math.max(1, Math.floor(Math.min(preferredWidth || 2, maxWidth)));
    return [width, Math.max(1, Math.round(width * 0.75))];
  }
  const limit = maxWidth / Math.max(w, h / 0.75);
  if (limit < 1) return [Math.max(1, Math.floor(w * limit)), Math.max(1, Math.floor(h * limit))];
  const target = Math.max(preferredWidth, 2 * rect.width);
  const scale = limit >= 2 && target >= 1.5 * w ? 2 : 1;
  return [w * scale, h * scale];
}

export function createDotRenderer(canvas, radius, light = () => false, preferredWidth = () => 0) {
  const gl = canvas.getContext('webgl', {
    antialias: true,
    alpha: false,
    preserveDrawingBuffer: true,
  });
  // Bound framebuffer memory independently of solver resolution.
  const limits = gl ? gl.getParameter(gl.MAX_VIEWPORT_DIMS) : [8192, 8192];
  const maxWidth = Math.min(
    Math.floor(Math.sqrt(16_000_000 / 0.75)),
    limits[0],
    limits[1] / 0.75,
    gl ? gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) : 8192
  );
  function resize() {
    const rect = canvas.getBoundingClientRect();
    const [width, height] = printBufferSize(
      rect,
      globalThis.devicePixelRatio || 1,
      preferredWidth(),
      maxWidth
    );
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    return width / Math.max(1, rect.width);
  }
  if (!gl) {
    const context = canvas.getContext('2d');
    if (!context) throw new Error('This browser could not create a drawing surface.');
    const draw = (dots, mesh = null, colors = null) => {
      const scale = resize();
      paintPrint(context, dots, radius(), mesh, canvas.width / scale, light(), colors);
      return 0;
    };
    draw.tracks = (timeline, now, colors) =>
      draw(timeline.sample(now, radius(), colors), null, timeline.sampledColors);
    let solid;
    draw.fades = (fades, now) => {
      const v = fades.vertices;
      const offsets = fades.offsets,
        residual = fades.residual(now);
      if (!solid || solid.length < v.length) solid = new Float32Array(v.length);
      let end = 0;
      for (let k = 0; k < v.length; k += 3) {
        if (v[k + 2] !== 1) continue;
        const p = (k / 3) * 2;
        solid[end] = v[k] + (offsets ? residual * offsets[p] : 0);
        solid[end + 1] = v[k + 1] + (offsets ? residual * offsets[p + 1] : 0);
        end += 3;
      }
      draw(solid.subarray(0, end));
      const r = radius() * canvas.width;
      for (let k = 0; k < v.length; k += 3) {
        if (v[k + 2] === 1) continue;
        context.globalAlpha = fades.opacity(k / 3, now);
        context.beginPath();
        context.arc(v[k] * canvas.width, v[k + 1] * canvas.height, r, 0, 2 * Math.PI);
        context.fill();
      }
      context.globalAlpha = 1;
      return 0;
    };
    draw.backend = 'canvas2d';
    return draw;
  }
  const precision = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT).precision
    ? 'highp'
    : 'mediump';
  function shader(type, code) {
    const s = gl.createShader(type);
    gl.shaderSource(s, code);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(vertex, fragment) {
    const p = gl.createProgram();
    const v = shader(gl.VERTEX_SHADER, vertex),
      f = shader(gl.FRAGMENT_SHADER, `precision ${precision} float;\n${fragment}`);
    gl.attachShader(p, v);
    gl.attachShader(p, f);
    gl.linkProgram(p);
    gl.deleteShader(v);
    gl.deleteShader(f);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }
  const dotsProgram = program(
    `
    attribute vec3 aColor; varying lowp vec3 markColor;
    attribute vec3 aPoint; attribute vec2 aEnd; attribute vec2 aTiming;
    varying lowp float opacity;
    uniform float residual;
    uniform float elapsed; uniform float animated; uniform vec2 viewport; uniform float dotRadius;
    varying ${precision} vec2 center; varying ${precision} float pixelRadius;
    void main() {
      markColor=aColor;
      vec2 p = aPoint.xy;
      opacity = 1.0;
      if (animated > 0.5) {
        float t = clamp(elapsed / max(aTiming.x, 0.0001), 0.0, 1.0);
        p = mix(p, aEnd, t);
      } else if (animated < -0.5) {
        p += residual * aEnd;
        float phase = aPoint.z + elapsed;
        opacity = smoothstep(0.0, 1.0, aPoint.z < 0.0 ? -phase : phase);
      }
      gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
      if (animated > 0.5 && aTiming.y > 0.5 && elapsed >= aTiming.x) gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
      center = vec2(p.x, 1.0 - p.y) * viewport;
      pixelRadius = dotRadius * viewport.x;
      gl_PointSize = ceil(pixelRadius * 2.0 + 2.0);
    }`,
    `
    varying ${precision} vec2 center; varying ${precision} float pixelRadius;
    varying lowp vec3 markColor;
    varying lowp float opacity;
    float coverage(vec2 p) {
      return 1.0 - smoothstep(max(0.0, pixelRadius - 0.25), pixelRadius + 0.25, length(p));
    }
    void main() {
      // Keep the true subpixel center independently of sprite size rounding.
      // Four filtered samples stabilize tiny circles without another full-size
      // framebuffer or extra draw calls. Every dot retains its physical radius.
      vec2 p = gl_FragCoord.xy - center;
      float a = 0.25 * (coverage(p + vec2(-0.25, -0.25)) + coverage(p + vec2(0.25, -0.25))
                      + coverage(p + vec2(-0.25, 0.25)) + coverage(p + vec2(0.25, 0.25)));
      if (pixelRadius <= 0.0) discard;
      gl_FragColor = vec4(markColor, a * opacity);
    }`
  );
  const buffer = gl.createBuffer();
  const point = gl.getAttribLocation(dotsProgram, 'aPoint'),
    end = gl.getAttribLocation(dotsProgram, 'aEnd'),
    timing = gl.getAttribLocation(dotsProgram, 'aTiming');
  const viewportUniform = gl.getUniformLocation(dotsProgram, 'viewport'),
    radiusUniform = gl.getUniformLocation(dotsProgram, 'dotRadius');
  const color = gl.getAttribLocation(dotsProgram, 'aColor');
  let colorBuffer = null,
    uploadedColors = null;
  function bindColors(colors) {
    if (!colors) {
      gl.disableVertexAttribArray(color);
      gl.vertexAttrib3f(color, ...printTheme(light()).inkRGB.map((x) => x / 255));
      return 0;
    }
    colorBuffer ??= gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuffer);
    const changed = colors !== uploadedColors;
    if (changed) {
      gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
      uploadedColors = colors;
    }
    gl.enableVertexAttribArray(color);
    gl.vertexAttribPointer(color, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    return changed ? colors.byteLength : 0;
  }
  const elapsedUniform = gl.getUniformLocation(dotsProgram, 'elapsed'),
    residualUniform = gl.getUniformLocation(dotsProgram, 'residual'),
    animatedUniform = gl.getUniformLocation(dotsProgram, 'animated');
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(...PAPER, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  let uploadedVersion = -1,
    uploadedTimeline = null;
  let meshRenderer = null; // No line shaders, buffers, or uploads until enabled.
  function begin(mesh = null) {
    const scale = resize();
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(...printTheme(light()).paperRGB.map((x) => x / 255), 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    let bytes = 0;
    if (mesh?.length) {
      meshRenderer ??= createMeshRenderer();
      bytes = meshRenderer(mesh, scale);
    }
    gl.useProgram(dotsProgram);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(point);

    gl.uniform2f(viewportUniform, canvas.width, canvas.height);
    gl.uniform1f(radiusUniform, radius());
    return bytes;
  }
  const draw = (dots, mesh = null, colors = null) => {
    const bytes = begin(mesh) + bindColors(colors);
    gl.uniform1f(animatedUniform, 0);
    gl.disableVertexAttribArray(end);
    gl.disableVertexAttribArray(timing);
    gl.vertexAttribPointer(point, 2, gl.FLOAT, false, 12, 0);
    gl.bufferData(gl.ARRAY_BUFFER, dots, gl.DYNAMIC_DRAW);
    uploadedVersion = -1;
    gl.drawArrays(gl.POINTS, 0, dots.length / 3);
    return bytes + dots.byteLength;
  };
  function upload(state, vertices) {
    if (uploadedVersion === state.version && uploadedTimeline === state) return 0;
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.DYNAMIC_DRAW);
    uploadedVersion = state.version;
    uploadedTimeline = state;
    return vertices.byteLength;
  }
  let offsetBuffer = null;
  draw.fades = (fades, now) => {
    begin();
    gl.uniform1f(animatedUniform, -1);
    gl.uniform1f(elapsedUniform, fades.step(now));
    gl.uniform1f(residualUniform, fades.residual(now));
    let bytes = bindColors(null) + upload(fades, fades.vertices);
    if (fades.offsets) {
      offsetBuffer ??= gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, offsetBuffer);
      if (bytes) {
        gl.bufferData(gl.ARRAY_BUFFER, fades.offsets, gl.DYNAMIC_DRAW);
        bytes += fades.offsets.byteLength;
      }
      gl.enableVertexAttribArray(end);
      gl.vertexAttribPointer(end, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    } else gl.disableVertexAttribArray(end);
    gl.disableVertexAttribArray(timing);
    gl.vertexAttribPointer(point, 3, gl.FLOAT, false, 12, 0);
    gl.drawArrays(gl.POINTS, 0, fades.count);
    return bytes;
  };
  draw.tracks = (timeline, now, colors = null) => {
    begin();
    gl.uniform1f(animatedUniform, 1);
    gl.uniform1f(elapsedUniform, timeline.elapsed(now));
    const bytes = bindColors(colors) + upload(timeline, timeline.tracks);
    gl.enableVertexAttribArray(end);
    gl.enableVertexAttribArray(timing);
    gl.vertexAttribPointer(point, 2, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(end, 2, gl.FLOAT, false, 24, 8);
    gl.vertexAttribPointer(timing, 2, gl.FLOAT, false, 24, 16);
    gl.drawArrays(gl.POINTS, 0, timeline.count);
    return bytes;
  };
  draw.backend = 'webgl';
  return draw;

  function createMeshRenderer() {
    const instance = gl.getExtension('ANGLE_instanced_arrays');
    const meshBuffer = gl.createBuffer();
    let uploaded = null;
    const p = instance
      ? program(
          `
      attribute vec2 corner; attribute vec2 start; attribute vec2 finish;
      uniform vec2 viewport; uniform float halfWidth;
      varying ${precision} float across;
      void main() {
        vec2 a = start * viewport, b = finish * viewport;
        vec2 d = b - a, normal = vec2(-d.y, d.x) / max(length(d), 0.00001);
        across = corner.y * (halfWidth + 1.0);
        vec2 position = mix(a, b, corner.x) + normal * across;
        gl_Position = vec4(position.x / viewport.x * 2.0 - 1.0, 1.0 - position.y / viewport.y * 2.0, 0.0, 1.0);
      }`,
          `
      uniform float halfWidth; uniform vec3 meshInk; varying ${precision} float across;
      void main() { float a = 1.0 - smoothstep(max(0.0, halfWidth - 0.5), halfWidth + 0.5, abs(across));
        gl_FragColor = vec4(meshInk, ${MESH[3]} * a); }
      `
        )
      : program(
          `
      attribute vec2 start;
      void main() { gl_Position = vec4(start.x * 2.0 - 1.0, 1.0 - start.y * 2.0, 0.0, 1.0); }
      `,
          `uniform vec3 meshInk; void main() { gl_FragColor = vec4(meshInk, ${MESH[3]}); }`
        );
    const a = gl.getAttribLocation(p, 'start'),
      b = gl.getAttribLocation(p, 'finish'),
      corner = gl.getAttribLocation(p, 'corner');
    const meshInk = gl.getUniformLocation(p, 'meshInk');
    const viewport = gl.getUniformLocation(p, 'viewport'),
      halfWidth = gl.getUniformLocation(p, 'halfWidth');
    let quad;
    if (instance) {
      quad = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quad);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 1, -1, 0, 1, 1, 1]), gl.STATIC_DRAW);
    }
    return (segments, scale) => {
      // Attribute locations are program-specific; clear the dot layout before
      // configuring instanced lines and restore all divisors after drawing.
      for (const location of [point, end, timing, color]) gl.disableVertexAttribArray(location);
      gl.useProgram(p);
      gl.uniform3f(meshInk, ...printTheme(light()).mesh.map((x) => x / 255));
      gl.bindBuffer(gl.ARRAY_BUFFER, meshBuffer);
      let bytes = 0;
      if (uploaded !== segments) {
        gl.bufferData(gl.ARRAY_BUFFER, segments, gl.DYNAMIC_DRAW);
        uploaded = segments;
        bytes = segments.byteLength;
      }
      gl.enableVertexAttribArray(a);
      if (instance) {
        gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 16, 0);
        instance.vertexAttribDivisorANGLE(a, 1);
        gl.enableVertexAttribArray(b);
        gl.vertexAttribPointer(b, 2, gl.FLOAT, false, 16, 8);
        instance.vertexAttribDivisorANGLE(b, 1);
        gl.bindBuffer(gl.ARRAY_BUFFER, quad);
        gl.enableVertexAttribArray(corner);
        gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 8, 0);
        gl.uniform2f(viewport, canvas.width, canvas.height);
        gl.uniform1f(halfWidth, (0.55 * scale) / 2);
        instance.drawArraysInstancedANGLE(gl.TRIANGLE_STRIP, 0, 4, segments.length / 4);
        instance.vertexAttribDivisorANGLE(a, 0);
        instance.vertexAttribDivisorANGLE(b, 0);
        gl.disableVertexAttribArray(b);
        gl.disableVertexAttribArray(corner);
      } else {
        gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 8, 0);
        gl.lineWidth(1);
        gl.drawArrays(gl.LINES, 0, segments.length / 2);
      }
      gl.disableVertexAttribArray(a);
      return bytes;
    };
  }
}
