import assert from 'node:assert/strict';
import { access, readFile } from 'node:fs/promises';
import { Script } from 'node:vm';
import { posix } from 'node:path';

const html = await readFile('dist/index.html', 'utf8');
const license = await readFile('LICENSE', 'utf8');
assert.equal(await readFile('dist/LICENSE', 'utf8'), license);
const notices = html.match(/<script>\/\*!([\s\S]*?)\*\//)?.[1];
assert.ok(notices?.includes(license), 'Standalone studio is missing the project license');
for (const name of ['three', 'd3-delaunay', 'delaunator', 'robust-predicates']) {
  const text = await readFile('node_modules/' + name + '/LICENSE', 'utf8');
  assert.equal(notices.split(text.trim()).length, 2, 'Expected one license for ' + name);
}
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length, 2);
for (const [, code] of scripts) new Script(code);
assert.doesNotMatch(
  html,
  /<script[^>]+src=|<link rel="stylesheet"|<!-- (scene|studio|styles) -->/
);
for (const [, target] of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
  if (target === './') continue;
  assert.match(target, /^(https?:|data:|#)/, 'Unexpected external file ' + target);
}

for (const file of ['README.md', 'docs/README.md']) {
  const markdown = await readFile(file, 'utf8');
  for (const [, target] of markdown.matchAll(/\]\(([^)]+)\)/g)) {
    if (!/^https?:/.test(target)) await access(posix.join(posix.dirname(file), target));
  }
}
console.log('Checked studio scripts, licenses and local links.');
