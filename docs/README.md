# Studio

Use Node.js 20.11 or later. Run `npm ci`, then `npm run dev` and open [localhost](http://127.0.0.1:4173/). Restart the server after editing the source.

- `npm run check` runs the tests, builds the studio and checks the output.
- `npm run build` writes a standalone `dist/index.html` with the studio and all four scenes.

## Source

[The studio](../src/app.js) connects [input and controls](../src/studio/) to the [worker](../src/worker.js) and [print renderer](../src/print/). [Geometry](../src/geometry/) contains the cell integrals and [WebGPU shaders](../src/geometry/shaders/). Tests follow the same layout under [tests](../tests/), with the independent numerical calculations in [reference](../tests/reference/).

## Looking around

Drag to turn a scene. Scroll or pinch over a detail to move closer. Shift-drag or use two fingers to pan. Home returns to the opening view. Space controls playback and R turns the camera.

Press O to open a file, C to start or stop the camera and S to show settings. The browser processes the frames locally. Pause and let the dots settle before saving a 4096 × 3072 PNG or an SVG with one circle per dot.

## From a frame to a print

The [stage](../src/scenes/stage.js) renders a scene into the same image pipeline as a photograph or video. The [worker](../src/worker.js) receives luminance samples. It has no access to the camera or the scene geometry.

In the default WebGPU solver, [registration](../src/transport/registration.js) first tests for a translation of the whole picture. For the remaining change in ink density, the [pressure solve](../src/transport/pressure.js) balances moving ink against adding or removing it. With midpoint density $r$ and local source cost $L^2$, the linearized equation is

$$
-\nabla\cdot(r\nabla u) + ru/L^2 = \rho_{new} - \rho_{old}.
$$

The velocity $\nabla u$ carries dots between frames. [Local passes](../src/transport/ink.js) adjust their number and spacing. [Fades](../src/print/dot-fades.js) and the small motions of neighboring dots affect the preview only. Exports use the solved positions.

[Hot mode](../src/mixing/escorted-baoab.js) gives each dot a velocity. On a moving image, the [transport step](../src/mixing/ensemble-escort.js) carries the dots to the next frame. On a still, the [sampler](../src/mixing/baoab.js) alternates force updates, motion and a thermostat. Its default momentum setting, Settle, uses Persistent for the first 800 sampling steps on a held image, then returns to Balanced. Moving images use Balanced throughout. Choose another setting under Motion to keep a fixed momentum. Browsers without WebGPU use a smaller [CPU solve](../src/geometry/engine.js).

## Scene notes

[Cactus wren](../src/scenes/wren.js) assembles the [bird and prickly pear](../src/scenes/wren/). [The tower](../src/scenes/tower.js) builds the architecture and the surrounding landscape.

The [Mandelbulb](../src/scenes/mandelbulb.js) uses a power-eight distance estimate. At 2,048× the center ray supplies a [reference orbit](../src/scenes/bulb-orbit.js) in double precision. Each nearby ray carries its difference from that orbit through the angle doublings. For a complex square this difference is $d(2a+d)$, which avoids subtracting two almost equal squares. Once the paths separate, the shader continues directly.

Light falls from the upper left. The reach of cast shadows shrinks with the view, so small ridges can catch light inside a much larger fold. Exposure stays fixed as you pan. Switching paper changes the backdrop and keeps the same ridges lit.

During motion, the [Mandelbulb preview](../src/scenes/bulb-preview.js) measures how long it takes to render the surface and place the dots. It increases resolution when frames consistently finish early and steps down if they run long. Detail sets the maximum and the resolution used at rest. The dot budget and solver grid stay fixed throughout.

The view goes to $2^{26}$×. The orbit length and ray budget are finite. Very shallow angles, slow escapes and depth discontinuities can lose detail. See [Christensen on Mandelbulb distance estimates](https://blog.hvidtfeldts.net/index.php/2011/09/distance-estimated-3d-fractals-v-the-mandelbulb-different-de-approximations/).

The three shells in [Radiolaria](../src/scenes/radiolaria.js) follow [Nakaseko’s description of *Actinomma yosii*](https://www.mikrotax.org/radiolaria/index.php?id=260892). References for the form, short thorns and spine roots include [IODP Expedition 331, figure F14E](https://publications.iodp.org/proceedings/331/104/104_f14.htm), [Van de Paverd, plate 35](https://www.mikrotax.org/radiolaria/index.php?id=203033) and a [ZEISS Sigma micrograph](https://www.zeiss.com/microscopy/us/products/sem-fib-sem/sem/sigma.html).
