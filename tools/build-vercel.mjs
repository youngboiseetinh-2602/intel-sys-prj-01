import { copyFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const root = fileURLToPath(new URL('../', import.meta.url));
const source = resolve(root, 'diabetes-ai-site');
const output = resolve(root, 'dist');

// Match the URLs served by FastAPI without publishing the Python source or data.
mkdirSync(resolve(output, 'static'), { recursive: true });
copyFileSync(resolve(source, 'index.html'), resolve(output, 'index.html'));
for (const name of ['styles.css', 'app.js']) {
  copyFileSync(resolve(source, name), resolve(output, 'static', name));
}
console.log('Vercel frontend built: /, /static/styles.css, /static/app.js');
