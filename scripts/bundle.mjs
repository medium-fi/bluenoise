import { build } from 'esbuild';

export async function bundle(entry, options = {}) {
  const result = await build({
    entryPoints: [entry],
    bundle: true,
    write: false,
    format: 'iife',
    metafile: true,
    ...options,
  });
  // Only dependencies that contribute code to this bundle need to travel with it.
  const packages = new Set();
  const [output] = Object.values(result.metafile.outputs);
  for (const [path, input] of Object.entries(output.inputs)) {
    const root = path.match(/^(?:.*\/)?node_modules\/(?:@[^/]+\/)?[^/]+(?=\/)/);
    if (root && input.bytesInOutput > 0) packages.add(root[0]);
  }
  return { code: result.outputFiles[0].text, packages: [...packages] };
}

export function bundleWorker() {
  return bundle('src/worker.js');
}
