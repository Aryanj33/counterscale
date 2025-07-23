const fs = require('fs');
const path = require('path');

const buildDir = path.join(__dirname, 'packages/server/build/client');
const assetsDir = path.join(buildDir, 'assets');
const htmlFile = path.join(buildDir, '404.html');

// Find the hashed CSS file
const cssFile = fs.readdirSync(assetsDir).find(f => f.startsWith('globals-') && f.endsWith('.css'));
if (!cssFile) {
  console.error('No globals-*.css file found in assets directory!');
  process.exit(1);
}

const cssPath = `/assets/${cssFile}`;

// Read and patch 404.html
let html = fs.readFileSync(htmlFile, 'utf8');
html = html.replace(/<link rel="stylesheet" href="[^"]*"\s*\/?\>/, `<link rel="stylesheet" href="${cssPath}" />`);
fs.writeFileSync(htmlFile, html);

console.log(`Patched 404.html to use ${cssPath}`); 