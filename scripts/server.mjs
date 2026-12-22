import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';

const studio = new URL('../dist/index.html', import.meta.url);
const server = createServer(async (req, res) => {
  const pathname = req.url.split('?', 1)[0];
  if (pathname !== '/' && pathname !== '/index.html') {
    res.writeHead(404).end('Not found');
    return;
  }
  try {
    const html = await readFile(studio);
    res.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Cache-Control': 'no-store',
    });
    res.end(html);
  } catch {
    res.writeHead(503).end('Run npm run build to build the studio.');
  }
});
server.listen(Number(process.env.PORT || 4173), '127.0.0.1', () =>
  console.log('http://127.0.0.1:' + server.address().port)
);
