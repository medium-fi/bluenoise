import { readFile, writeFile, mkdir, rm, copyFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { bundle, bundleWorker } from './bundle.mjs';

process.chdir(fileURLToPath(new URL('..', import.meta.url)));
const read = (file) => readFile(file, 'utf8');

async function licenseComment(...bundles) {
  const roots = new Set(bundles.flatMap((bundle) => bundle.packages));
  const notices = [await read('LICENSE')];
  for (const root of [...roots].sort()) {
    const { name, version } = JSON.parse(await read(root + '/package.json'));
    const license = await read(root + '/LICENSE');
    if (!license.trim()) throw Error('Empty license for ' + name);
    notices.push(name + ' ' + version + '\n\n' + license);
  }
  const text = notices.join('\n');
  if (/\*\/|<\/script/i.test(text)) throw Error('Unsafe license text in script comment');
  return '/*!\n' + text + '\n*/\n';
}

// The studio can be copied as one HTML file.
const worker = await bundleWorker();
const studio = await bundle('src/app.js', {
  define: { WORKER_SOURCE: JSON.stringify(worker.code) },
});
const scene = await bundle('src/scenes/scenes.js', {
  globalName: 'BluenoiseScenes',
  // Three's ConvexHull addon imports geometry primitives from bare "three".
  // Share the studio's WebGPU entry point so it doesn't also bundle WebGL.
  plugins: [
    {
      name: 'three-webgpu',
      setup(builder) {
        builder.onResolve({ filter: /^three$/ }, () => ({
          path: fileURLToPath(import.meta.resolve('three/webgpu')),
        }));
      },
    },
  ],
  minify: true,
  legalComments: 'eof',
});
const licenses = await licenseComment(scene, studio, worker);
const script = (code) => '<script>' + code.replace(/<\/script/gi, '<\\/script') + '</script>';
let html = await read('src/studio.html');
for (const [key, value] of Object.entries({
  styles: '<style>' + (await read('src/style.css')) + '</style>',
  scene: script(licenses + scene.code),
  studio: script(studio.code),
})) {
  const marker = '<!-- ' + key + ' -->';
  if (html.split(marker).length !== 2) throw Error('Missing or repeated template slot ' + key);
  html = html.replace(marker, () => value);
}

await rm('dist', { recursive: true, force: true });
await mkdir('dist', { recursive: true });
await writeFile('dist/index.html', html);
await copyFile('LICENSE', 'dist/LICENSE');
console.log('Built dist/index.html');
