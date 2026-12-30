#!/usr/bin/env node
/**
 * Official EasyEDA Pro (`easyeda/easyeda-viewer`, Apache-2.0) headless schematic exporter.
 *
 * Usage:
 *   node jlc_viewer_export.mjs <project_path> <out_dir> [--width 2000] [--include-pcb]
 *
 * Exports ONLY `SCH_PAGE` documents (skipping SYMBOL / FOOTPRINT library docs!) to
 * `<out_dir>/sch_01.png`, `sch_02.png`, ... and prints a single JSON summary line on stdout.
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const OXME_ROOT = path.resolve(HERE, '..', '..', '..');
const VIEWER_ROOT = path.join(OXME_ROOT, 'tools', 'easyeda-viewer');
const DIST_HTML = path.join(VIEWER_ROOT, 'dist', 'index.html');

const require = createRequire(path.join(VIEWER_ROOT, 'package.json'));
const puppeteer = require('puppeteer-core');

const CHROME_CANDIDATES = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  `${process.env.LOCALAPPDATA || ''}/Google/Chrome/Application/chrome.exe`,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
];

function findChrome() {
  const candidates = [process.env.CHROME_PATH, ...CHROME_CANDIDATES].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  throw new Error('Chrome/Edge executable not found');
}

function readInput(input) {
  const abs = path.resolve(input);
  if (!existsSync(abs)) throw new Error(`Project not found: ${abs}`);
  const stat = statSync(abs);
  if (!stat.isDirectory()) return [[path.basename(abs), readFileSync(abs)]];
  const out = [];
  const walk = (dir, prefix) => {
    for (const name of readdirSync(dir)) {
      if (name === '.git' || name === 'node_modules') continue;
      const p = path.join(dir, name);
      const rel = prefix ? `${prefix}/${name}` : name;
      if (statSync(p).isDirectory()) walk(p, rel);
      else out.push([rel, readFileSync(p)]);
    }
  };
  walk(abs, '');
  if (!out.length) throw new Error(`Empty directory: ${abs}`);
  return out;
}

function parseArgs(argv) {
  const opts = { input: '', outDir: '', width: 2000, includePcb: false, maxSheets: 99 };
  const pos = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--width') opts.width = Number(argv[++i]);
    else if (a === '--max-sheets') opts.maxSheets = Number(argv[++i]);
    else if (a === '--include-pcb') opts.includePcb = true;
    else pos.push(a);
  }
  opts.input = pos[0] || '';
  opts.outDir = pos[1] || '';
  if (!opts.input || !opts.outDir) {
    throw new Error('Usage: node jlc_viewer_export.mjs <project_path> <out_dir> [--width 2000] [--include-pcb]');
  }
  return opts;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!existsSync(DIST_HTML)) {
    throw new Error(`easyeda-viewer dist/index.html not built at ${DIST_HTML}`);
  }
  const files = readInput(opts.input);
  const payload = files.map(([name, bytes]) => ({ name, dataBase64: bytes.toString('base64') }));
  const outDir = path.resolve(opts.outDir);
  mkdirSync(outDir, { recursive: true });

  const baseUrl = `file:///${DIST_HTML.replace(/\\/g, '/').replace(/^\//, '')}`;
  const browser = await puppeteer.launch({
    executablePath: findChrome(),
    headless: 'new',
    args: ['--hide-scrollbars', '--disable-gpu', '--force-device-scale-factor=1'],
    defaultViewport: { width: 1280, height: 900 },
  });

  try {
    const page = await browser.newPage();
    await page.goto(`${baseUrl}?chrome=canvas`, { waitUntil: 'networkidle0', timeout: 60000 });
    await page.waitForFunction(
      'window.easyedaViewer && typeof window.easyedaViewer.exportImage === "function"',
      { timeout: 30000 },
    );

    const docs = await page.evaluate(async (entries) => {
      const fs = entries.map(({ name, dataBase64 }) => {
        const bin = atob(dataBase64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const f = new File([bytes], name.split('/').pop() || name);
        Object.defineProperty(f, 'webkitRelativePath', { value: name });
        return f;
      });
      await window.easyedaViewer.loadProject(fs, {});
      return window.easyedaViewer.listDocuments() || [];
    }, payload);

    const schDocs = docs.filter((d) => String(d.docType || '').toUpperCase().includes('SCH'));
    const pcbDocs = opts.includePcb
      ? docs.filter((d) => String(d.docType || '').toUpperCase() === 'PCB')
      : [];

    const exported = [];
    let sIdx = 0;
    for (const doc of schDocs.slice(0, opts.maxSheets)) {
      sIdx += 1;
      const result = await page.evaluate(async ({ nodeId, width }) => {
        const r = await window.easyedaViewer.exportImage({
          nodeId,
          format: 'png',
          width,
          padding: 16,
          pixelRatio: 1,
        });
        return { width: r.width, height: r.height, dataURL: r.dataURL };
      }, { nodeId: doc.nodeId, width: opts.width });

      const fname = `sch_${String(sIdx).padStart(2, '0')}.png`;
      const outPath = path.join(outDir, fname);
      const body = result.dataURL.slice(result.dataURL.indexOf(',') + 1);
      writeFileSync(outPath, Buffer.from(body, 'base64'));
      exported.push({
        index: sIdx,
        title: doc.title,
        nodeId: doc.nodeId,
        docType: doc.docType,
        file: fname,
        width: result.width,
        height: result.height,
      });
    }

    let pIdx = 0;
    for (const doc of pcbDocs.slice(0, 1)) {
      pIdx += 1;
      const result = await page.evaluate(async ({ nodeId, width }) => {
        const r = await window.easyedaViewer.exportImage({
          nodeId,
          format: 'png',
          width,
          padding: 16,
          pixelRatio: 1,
        });
        return { width: r.width, height: r.height, dataURL: r.dataURL };
      }, { nodeId: doc.nodeId, width: opts.width });
      const fname = 'pcb_viewer.png';
      const outPath = path.join(outDir, fname);
      const body = result.dataURL.slice(result.dataURL.indexOf(',') + 1);
      writeFileSync(outPath, Buffer.from(body, 'base64'));
      exported.push({
        index: pIdx,
        title: doc.title,
        nodeId: doc.nodeId,
        docType: doc.docType,
        file: fname,
        width: result.width,
        height: result.height,
      });
    }

    console.log(JSON.stringify({ ok: true, total_docs: docs.length, sch_count: schDocs.length, exported }));
  } finally {
    await browser.close().catch(() => {});
  }
}

main().catch((err) => {
  console.error(JSON.stringify({ ok: false, error: String(err?.message || err) }));
  process.exit(1);
});
