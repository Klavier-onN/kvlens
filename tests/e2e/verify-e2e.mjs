import puppeteer from 'puppeteer-core';
import assert from 'node:assert/strict';
import http from 'node:http';
import { execFile, execFileSync, exec, spawn } from 'node:child_process';
import { promisify } from 'node:util';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const execAsync = promisify(exec);
const execFileAsync = promisify(execFile);
const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function detectChromeExecutable() {
  if (
    process.env.PUPPETEER_EXECUTABLE_PATH &&
    fs.existsSync(process.env.PUPPETEER_EXECUTABLE_PATH)
  ) {
    return process.env.PUPPETEER_EXECUTABLE_PATH;
  }
  const candidates =
    process.platform === 'darwin'
      ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
      : process.platform === 'win32'
        ? [
            process.env.PROGRAMFILES
              ? path.join(process.env.PROGRAMFILES, 'Google', 'Chrome', 'Application', 'chrome.exe')
              : '',
            process.env['PROGRAMFILES(X86)']
              ? path.join(process.env['PROGRAMFILES(X86)'], 'Google', 'Chrome', 'Application', 'chrome.exe')
              : '',
          ].filter(Boolean)
        : [
            '/usr/bin/google-chrome',
            '/usr/bin/google-chrome-stable',
            '/usr/bin/chromium',
            '/usr/bin/chromium-browser',
            '/snap/bin/chromium',
          ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  try {
    const found = execFileSync(
      'sh',
      ['-c', 'command -v google-chrome || command -v chromium || command -v chromium-browser'],
      { encoding: 'utf8' },
    ).trim();
    if (found) return found;
  } catch {
    // Fall through to descriptive error below.
  }
  throw new Error(
    'No Chrome/Chromium binary found. Set PUPPETEER_EXECUTABLE_PATH to a Chrome executable.',
  );
}

async function startMockServer() {
  const server = http.createServer((req, res) => {
    if (req.method === 'POST' && req.url.startsWith('/v1/chat/completions')) {
      let body = '';
      req.on('data', (d) => {
        body += d;
      });
      req.on('end', () => {
        const parsed = JSON.parse(body || '{}');
        const model = String(parsed.model || 'mock-model');
        const n = Math.min(32, Number(parsed.max_tokens) || 16);
        res.writeHead(200, {
          'Content-Type': 'text/event-stream',
          'Cache-Control': 'no-cache',
          Connection: 'close',
        });
        const writeChunk = (delta, usage) => {
          const payload = { id: 'chatcmpl-e2e', object: 'chat.completion.chunk', model, choices: [{ index: 0, delta, finish_reason: usage ? 'length' : null }] };
          if (usage) payload.usage = usage;
          res.write(`data: ${JSON.stringify(payload)}\n\n`);
        };

        // SSE keep-alive comment that must not be counted as first token.
        res.write(': keep-alive ping\n\n');
        setTimeout(() => {
          if (model.includes('reasoning-only')) {
            let i = 0;
            const tick = () => {
              if (i < 4) {
                i += 1;
                writeChunk({ reasoning_content: 'think', content: '' });
                setTimeout(tick, 4);
              } else {
                writeChunk({}, { prompt_tokens: 512, completion_tokens: 4, total_tokens: 516 });
                res.write('data: [DONE]\n\n');
                res.end();
              }
            };
            tick();
            return;
          }
          if (model.includes('reasoning')) {
            let step = 0;
            const tick = () => {
              if (step < 5) {
                writeChunk({ reasoning_content: 'think', content: '' });
                step += 1;
                setTimeout(tick, 6);
              } else if (step < 11) {
                writeChunk({ content: 'ans' });
                step += 1;
                setTimeout(tick, 3);
              } else {
                writeChunk({}, { prompt_tokens: 512, completion_tokens: 11, total_tokens: 523 });
                res.write('data: [DONE]\n\n');
                res.end();
              }
            };
            tick();
            return;
          }
          const delayFirst = model.includes('slow') ? 140 : 35;
          const delayNext = model.includes('slow') ? 60 : 4;
          setTimeout(() => {
            let i = 0;
            const target = model.includes('reasoning') ? 11 : Math.max(1, Math.min(n, 12));
            const send = () => {
              if (i < target) {
                i += 1;
                writeChunk({ content: 'tok' });
                setTimeout(send, delayNext);
              } else {
                writeChunk({}, { prompt_tokens: 512, completion_tokens: target, total_tokens: 512 + target });
                res.write('data: [DONE]\n\n');
                res.end();
              }
            };
            send();
          }, delayFirst);
        }, 15);
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  return { server, url: `http://127.0.0.1:${port}/v1` };
}

async function startPreviewServer(preferredPort) {
  const viteBin = path.join(REPO_ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const port = preferredPort + attempt;
    const child = spawn(
      process.execPath,
      [viteBin, 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
      { cwd: REPO_ROOT, stdio: ['ignore', 'pipe', 'pipe'] },
    );
    const ready = await new Promise((resolve) => {
      let settled = false;
      const finish = (ok) => {
        if (!settled) {
          settled = true;
          resolve(ok);
        }
      };
      const timer = setTimeout(() => finish(false), 12000);
      child.stdout.on('data', (chunk) => {
        const text = String(chunk);
        if (text.includes(String(port))) {
          clearTimeout(timer);
          finish(true);
        }
      });
      child.stderr.on('data', () => {});
      child.on('exit', (code) => {
        clearTimeout(timer);
        finish(false && code === 0);
      });
    });
    if (ready) {
      const baseUrl = `http://127.0.0.1:${port}/`;
      // Confirm HTTP 200 before returning.
      for (let i = 0; i < 20; i += 1) {
        try {
          const res = await fetch(baseUrl);
          if (res.ok) return { baseUrl, child };
        } catch {
          // Server still starting.
        }
        await sleep(150);
      }
    }
    child.kill('SIGTERM');
  }
  throw new Error('Could not start vite preview server on available ports.');
}

function pageUrl(baseUrl, search = '') {
  const u = new URL(baseUrl);
  u.search = search;
  return u.toString();
}

async function runCli(extraArgs, timeoutMs = 120000) {
  const benchSrc = path.join(REPO_ROOT, 'bench', 'src');
  // Use async execFile so the in-process mock HTTP server event loop stays unblocked.
  const { stdout } = await execFileAsync('python3', ['-m', 'kvlens', ...extraArgs], {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONPATH: benchSrc },
    encoding: 'utf8',
    timeout: timeoutMs,
    maxBuffer: 16 * 1024 * 1024,
  });
  return stdout;
}

async function setReactInput(page, labelStartsWith, value) {
  const ok = await page.evaluate(
    (labelText, val) => {
      const scope = document.querySelector('.view-container:not([hidden])') || document;
      const labels = [...scope.querySelectorAll('.field label')];
      const label = labels.find((l) => l.textContent.trim().startsWith(labelText));
      if (!label) return false;
      const control = document.getElementById(label.getAttribute('for'));
      if (!control) return false;
      const proto =
        control instanceof HTMLTextAreaElement
          ? HTMLTextAreaElement.prototype
          : HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(control, val);
      control.dispatchEvent(new Event('input', { bubbles: true }));
      control.dispatchEvent(new Event('change', { bubbles: true }));
      return true;
    },
    labelStartsWith,
    value,
  );
  assert.ok(ok, `Input with label "${labelStartsWith}" not found`);
}

async function clickVisibleButton(page, selector, text) {
  const ok = await page.evaluate(
    (sel, label) => {
      const btn = [...document.querySelectorAll(sel)].find(
        (b) => b.offsetParent !== null && b.textContent.trim().includes(label),
      );
      if (!btn) return false;
      btn.click();
      return true;
    },
    selector,
    text,
  );
  assert.ok(ok, `Visible button "${text}" matching "${selector}" not found`);
}

async function ensureSimRunning(page, desiredRunning) {
  for (let i = 0; i < 3; i += 1) {
    const isRunning = await page.evaluate(
      () => document.querySelector('.view-container:not([hidden]) .lens-transport .btn-primary')?.textContent?.trim() === '暂停',
    );
    if (isRunning === desiredRunning) return;
    await page.click('.view-container:not([hidden]) .lens-transport .btn-primary');
    await sleep(120);
  }
}

async function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kvlens-e2e-'));
  const summary = { passed: [], consoleErrors: [] };
  const pass = (name) => {
    summary.passed.push(name);
    console.log(`PASS  ${name}`);
  };

  let preview = null;
  let browser = null;
  const mock = await startMockServer();
  const baseUrl = process.env.BASE_URL || null;

  try {
    const effectiveBase = baseUrl || (preview = await startPreviewServer(4173 + Math.floor(Math.random() * 300))).baseUrl;
    const executablePath = detectChromeExecutable();
    browser = await puppeteer.launch({
      executablePath,
      headless: true,
      args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage'],
      defaultViewport: { width: 1440, height: 900 },
    });
    const page = await browser.newPage();
    page.on('pageerror', (err) => summary.consoleErrors.push(`pageerror: ${err.message}`));
    page.on('console', (msg) => {
      if (msg.type() === 'error') summary.consoleErrors.push(msg.text());
    });

    // ---------- 1. Initial simulator & clean local state ----------
    await page.goto(effectiveBase, { waitUntil: 'domcontentloaded' });
    await page.evaluate(() => {
      localStorage.clear();
      localStorage.setItem('kvlens.lang', 'zh');
    });
    await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }]);
    await page.goto(pageUrl(effectiveBase), { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('.kv-canvas', { visible: true, timeout: 20000 });
    await sleep(1200);
    const simInit = await page.evaluate(() => ({
      primaryBtn: document.querySelector('.view-container:not([hidden]) .lens-transport .btn-primary')?.textContent?.trim(),
      clock: document.querySelector('.lens-meta-row')?.textContent || '',
    }));
    assert.equal(simInit.primaryBtn, '暂停', 'Simulator auto-runs on load');
    await sleep(700);
    const simClock2 = await page.evaluate(() => document.querySelector('.lens-meta-row')?.textContent || '');
    assert.notEqual(simInit.clock, simClock2, 'Simulator clock advances');
    pass('Simulator initial run and shared physics loop');

    await clickVisibleButton(page, '.preset-bar .seg-item', 'KV 显存极限与抢占');
    await ensureSimRunning(page, true);
    await sleep(3500);
    const preemptVal = await page.evaluate(() => {
      const items = [...document.querySelectorAll('.view-container:not([hidden]) .stat-item')];
      const item = items.find((s) => s.textContent.includes('累计抢占'));
      return Number(item?.querySelector('.stat-value')?.textContent || '0');
    });
    assert.ok(preemptVal > 0, `Preemption preset triggers recomputation (got ${preemptVal})`);
    pass('Simulator KV pressure triggers preemption');

    // ---------- 2. Planner basics & URL tab sync ----------
    await page.click('.main-nav .nav-tab:nth-child(2)');
    await page.waitForSelector('.conclusion-panel');
    await sleep(250);
    const plannerUrl = page.url();
    assert.ok(plannerUrl.includes('tab=planner'), `Planner URL synced: ${plannerUrl}`);
    const hero = await page.$eval('.view-container:not([hidden]) .hero-figure', (el) => el.textContent.trim());
    assert.ok(hero.startsWith('TP='));
    pass('Planner renders and URL ?tab=planner stays compatible');

    // ---------- 3. Real CLI closed-loop v2 -> calibration profile -> TP fingerprint binding ----------
    const closedJsonPath = path.join(tmpDir, 'closed-v2.json');
    await runCli([
      '--url', mock.url,
      '--model', 'mock-32b',
      '--concurrency', '1,4,8',
      '--requests', '6',
      '--input-tokens', '512',
      '--output-tokens', '10',
      '--warmup', '1',
      '--no-html',
      '--out', closedJsonPath,
    ]);
    const closedReport = JSON.parse(fs.readFileSync(closedJsonPath, 'utf8'));
    assert.equal(closedReport.schema, 'kvlens.benchmark/v2');
    assert.equal(closedReport.config.mode, 'closed-loop');
    assert.ok(closedReport.levels.every((l) => l.mode === 'closed-loop' && l.ttftFirstMs));
    pass('Python CLI emits kvlens.benchmark/v2 closed-loop report');

    await page.click('.main-nav .nav-tab:nth-child(3)');
    await page.waitForSelector('.view-container:not([hidden]) input[type="file"]');
    const fileInput = await page.$('.view-container:not([hidden]) input[type="file"]');
    await fileInput.uploadFile(closedJsonPath);
    await page.waitForSelector('.view-container:not([hidden]) .report-summary-block', { timeout: 15000 });
    await page.select('.view-container:not([hidden]) .tp-match-row select', '2');
    await sleep(200);
    const benchBadges1 = await page.$$eval('.view-container:not([hidden]) .report-badges .badge', (els) => els.map((e) => e.textContent.trim()));
    assert.ok(benchBadges1.some((s) => s.includes('真实压测报告')), `Expected measured badge, got ${benchBadges1.join(',')}`);
    assert.ok(benchBadges1.includes('闭环压测'));

    await page.click('.view-container:not([hidden]) .cal-actions .btn-primary');
    await page.waitForSelector('.view-container:not([hidden]) .applied-confirm', { timeout: 10000 });
    await page.click('.view-container:not([hidden]) .applied-confirm .btn');
    await sleep(400);

    const calState1 = await page.evaluate(() => {
      const visible = document.querySelector('.view-container:not([hidden])');
      return {
        pickedTp: [...visible.querySelectorAll('.tp-pick')].find((b) => b.getAttribute('aria-pressed') === 'true')?.textContent.trim(),
        badges: [...visible.querySelectorAll('.badge')].map((b) => b.textContent.trim()),
        advancedExpanded: visible.querySelector('.disclosure-toggle')?.getAttribute('aria-expanded'),
      };
    });
    assert.equal(calState1.pickedTp, 'TP=2', `Planner focused calibrated TP=2, got ${calState1.pickedTp}`);
    assert.ok(calState1.badges.includes('已应用实测校准参数'), 'Calibrated badge visible at matching TP=2');
    pass('Calibration profile saved and auto-focused on matching TP=2');

    // Switch to a non-matching TP -> calibration must NOT be applied globally.
    await page.evaluate(() => {
      const btns = [...document.querySelectorAll('.view-container:not([hidden]) .tp-pick')];
      (btns.find((b) => b.textContent.trim() === 'TP=4') || btns.find((b) => b.textContent.trim() !== 'TP=2'))?.click();
    });
    await sleep(250);
    const calStateOtherTp = await page.evaluate(() => {
      const visible = document.querySelector('.view-container:not([hidden])');
      return {
        tp: [...visible.querySelectorAll('.tp-pick')].find((b) => b.getAttribute('aria-pressed') === 'true')?.textContent.trim(),
        badges: [...visible.querySelectorAll('.badge')].map((b) => b.textContent.trim()),
        hintText: visible.querySelector('.status-banner')?.textContent || '',
      };
    });
    assert.notEqual(calStateOtherTp.tp, 'TP=2');
    assert.ok(!calStateOtherTp.badges.includes('已应用实测校准参数'), 'Calibration badge hidden on non-matching TP');
    assert.ok(calStateOtherTp.hintText.includes('其他 TP'), `Other-topology hint shown: ${calStateOtherTp.hintText}`);

    // Simulator is currently at TP=1 (from preemption preset) -> non-matching TP must NOT show chip.
    await page.click('.main-nav .nav-tab:nth-child(1)');
    await sleep(250);
    const simChipTp1 = await page.evaluate(() => document.querySelector('.view-container:not([hidden]) .lens-meta-row')?.textContent || '');
    assert.ok(!simChipTp1.includes('当前 TP 已应用校准档案'), `Simulator at TP=1 does not inherit TP=2 profile: ${simChipTp1}`);
    // Switch simulator TP select to 2 -> matching fingerprint now activates the profile.
    const tpSelIndex = await page.evaluate(() => {
      const selects = [...document.querySelectorAll('.view-container:not([hidden]) select')];
      return selects.findIndex((s) => s.options.length >= 2 && [...s.options].every((o) => o.label.startsWith('TP=')));
    });
    assert.ok(tpSelIndex >= 0, 'Simulator TP select found');
    await page.select(`.view-container:not([hidden]) select >> nth=${tpSelIndex}`, '2').catch(async () => {
      await page.evaluate((idx) => {
        const sel = [...document.querySelectorAll('.view-container:not([hidden]) select')][idx];
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(sel, '2');
        sel.dispatchEvent(new Event('change', { bubbles: true }));
      }, tpSelIndex);
    });
    await sleep(250);
    const simCalChip = await page.evaluate(() => document.querySelector('.view-container:not([hidden]) .lens-meta-row')?.textContent || '');
    assert.ok(simCalChip.includes('当前 TP 已应用校准档案'), `Simulator at TP=2 shows matching calibration chip: ${simCalChip}`);
    pass('Calibration fingerprint binding isolates other TP and applies on match (Planner & Simulator)');

    // ---------- 4. Open-loop CLI --qps + CLI mutual exclusion + UI load mode command ----------
    const openJsonPath = path.join(tmpDir, 'open-v2.json');
    await runCli([
      '--url', mock.url,
      '--model', 'mock-slow-model',
      '--qps', '5,15,25',
      '--requests', '16',
      '--input-tokens', '256',
      '--output-tokens', '8',
      '--warmup', '1',
      '--no-html',
      '--out', openJsonPath,
    ]);
    const openReport = JSON.parse(fs.readFileSync(openJsonPath, 'utf8'));
    assert.equal(openReport.schema, 'kvlens.benchmark/v2');
    assert.equal(openReport.config.mode, 'open-loop');
    assert.deepEqual(openReport.config.qpsLevels, [5, 15, 25]);
    assert.ok(openReport.levels.every((l) => l.mode === 'open-loop' && typeof l.offeredQps === 'number' && l.rps > 0));
    const maxPeakInFlight = Math.max(...openReport.levels.map((l) => l.concurrency));
    assert.ok(maxPeakInFlight > 1, `Open-loop overlaps requests under slow server (peak in-flight=${maxPeakInFlight})`);

    let conflictFailed = false;
    try {
      await runCli(['--url', mock.url, '--model', 'mock-32b', '--qps', '2', '--concurrency', '4', '--requests', '2', '--out', path.join(tmpDir, 'bad.json')]);
    } catch (err) {
      conflictFailed = true;
      const exitCode = err.code ?? err.status;
      assert.equal(exitCode, 2, `Mutually exclusive flags exit with argparse code 2 (got ${exitCode})`);
    }
    assert.ok(conflictFailed, '--qps and --concurrency must be mutually exclusive');
    pass('Python CLI --qps open-loop Poisson arrivals and --concurrency mutual exclusion');

    await page.click('.main-nav .nav-tab:nth-child(3)');
    await sleep(200);
    await clickVisibleButton(page, '.view-container:not([hidden]) .seg-item', '开环 QPS');
    await sleep(150);
    const openCliText = await page.$eval('.view-container:not([hidden]) pre.code-block code', (el) => el.textContent);
    assert.ok(openCliText.includes('--qps'), `Open-loop CLI includes --qps: ${openCliText}`);
    assert.ok(!openCliText.includes('--concurrency'), 'Open-loop CLI omits --concurrency');
    await clickVisibleButton(page, '.view-container:not([hidden]) .seg-item', '闭环并发');
    await sleep(120);
    const closedCliText = await page.$eval('.view-container:not([hidden]) pre.code-block code', (el) => el.textContent);
    assert.ok(closedCliText.includes('--concurrency'));
    pass('Benchmark UI switches CLI command between --concurrency and --qps');

    // Upload real open-loop report via generated CLI command string from UI.
    await clickVisibleButton(page, '.view-container:not([hidden]) .seg-item', '开环 QPS');
    await sleep(120);
    await setReactInput(page, 'OpenAI 兼容 Base URL', mock.url);
    await setReactInput(page, '服务端模型名', 'mock-slow-model');
    await setReactInput(page, '目标 QPS 档位', '6,18');
    await setReactInput(page, '每档请求数', '12');
    const uiGeneratedCli = await page.$eval('.view-container:not([hidden]) pre.code-block code', (el) => el.textContent);
    const uiOpenOut = path.join(tmpDir, 'ui-open.json');
    const { stdout: uiCliStdout } = await execAsync(`${uiGeneratedCli} --warmup 1 --no-html --out "${uiOpenOut}"`, {
      cwd: REPO_ROOT,
      encoding: 'utf8',
      timeout: 120000,
    });
    assert.ok(uiCliStdout.length > 0);
    const uiOpenReport = JSON.parse(fs.readFileSync(uiOpenOut, 'utf8'));
    assert.equal(uiOpenReport.config.mode, 'open-loop');
    const fileInput2 = await page.$('.view-container:not([hidden]) input[type="file"]');
    await fileInput2.uploadFile(uiOpenOut);
    await page.waitForFunction(
      () => document.querySelector('.view-container:not([hidden])')?.innerText.includes('目标 QPS'),
      { timeout: 15000 },
    );
    const openUiState = await page.evaluate(() => {
      const root = document.querySelector('.view-container:not([hidden])');
      const headers = [...root.querySelectorAll('.data-table thead th')].map((th) => th.textContent.trim());
      const chartTitles = [...root.querySelectorAll('.chart-title, .line-chart-title, svg title')].map((e) => e.textContent);
      return {
        badges: [...root.querySelectorAll('.report-badges .badge')].map((e) => e.textContent.trim()),
        headers,
        body: root.innerText,
      };
    });
    assert.ok(openUiState.badges.includes('开环压测'));
    assert.ok(openUiState.headers.includes('目标 QPS'));
    assert.ok(openUiState.headers.includes('峰值在途'));
    assert.ok(openUiState.body.includes('TPOT p50 随目标 QPS 变化'));
    pass('Open-loop report uploaded and rendered with QPS/RPS and peak in-flight metrics');

    // ---------- 5. Reasoning model TTFT separation (ttftFirstMs vs answer ttftMs) ----------
    const reasonJsonPath = path.join(tmpDir, 'reasoning-v2.json');
    await runCli([
      '--url', mock.url,
      '--model', 'mock-reasoning-model',
      '--concurrency', '1,2',
      '--requests', '6',
      '--input-tokens', '512',
      '--output-tokens', '11',
      '--warmup', '1',
      '--no-html',
      '--out', reasonJsonPath,
    ]);
    const reasonReport = JSON.parse(fs.readFileSync(reasonJsonPath, 'utf8'));
    for (const level of reasonReport.levels) {
      assert.ok(
        level.ttftMs.p50 > level.ttftFirstMs.p50 + 10,
        `Answer TTFT (${level.ttftMs.p50}) exceeds first-token TTFT (${level.ttftFirstMs.p50}) by reasoning time`,
      );
      assert.ok(level.reasoningTokens.mean > 3, `Reasoning token count tracked: ${level.reasoningTokens.mean}`);
    }
    // Reasoning-only stream still succeeds via fallback TTFT.
    const reasonOnlyJson = path.join(tmpDir, 'reasoning-only.json');
    await runCli([
      '--url', mock.url,
      '--model', 'mock-reasoning-only-model',
      '--concurrency', '1',
      '--requests', '4',
      '--input-tokens', '256',
      '--output-tokens', '4',
      '--warmup', '1',
      '--no-html',
      '--out', reasonOnlyJson,
    ]);
    const reasonOnlyReport = JSON.parse(fs.readFileSync(reasonOnlyJson, 'utf8'));
    assert.equal(reasonOnlyReport.levels[0].errors, 0);
    assert.ok(reasonOnlyReport.levels[0].ttftMs.p50 >= reasonOnlyReport.levels[0].ttftFirstMs.p50);
    pass('Reasoning vs answer TTFT separation and reasoning-only fallback in CLI v2');

    const fileInput3 = await page.$('.view-container:not([hidden]) input[type="file"]');
    await fileInput3.uploadFile(reasonJsonPath);
    await page.waitForFunction(
      () => document.querySelector('.view-container:not([hidden])')?.innerText.includes('正文 TTFT p50'),
      { timeout: 15000 },
    );
    await clickVisibleButton(page, '.view-container:not([hidden]) .seg-item', '正文首 token');
    await sleep(150);
    const answerTitleShown = await page.evaluate(() => document.querySelector('.view-container:not([hidden])')?.innerText.includes('正文 TTFT p50 (ms)'));
    assert.ok(answerTitleShown, 'Answer TTFT curve toggle renders answer chart title');
    await clickVisibleButton(page, '.view-container:not([hidden]) .seg-item', '首 token（含思考）');
    pass('Benchmark UI displays dual TTFT columns and toggles first-token vs answer curves');

    // ---------- 6. Custom model config.json + custom GPU + URL share full state round-trip ----------
    await page.click('.main-nav .nav-tab:nth-child(2)');
    await sleep(250);
    await clickVisibleButton(page, '.view-container:not([hidden]) .disclosure-toggle', '自定义模型：粘贴 config.json');
    await clickVisibleButton(page, '.view-container:not([hidden]) .seg-item', '粘贴 config.json');
    await sleep(100);
    await setReactInput(page, '自定义显示名', 'E2E 自定义模型');
    const customConfig = JSON.stringify({
      model_type: 'qwen3',
      num_hidden_layers: 40,
      hidden_size: 2560,
      num_attention_heads: 20,
      num_key_value_heads: 4,
      head_dim: 128,
      intermediate_size: 6912,
      vocab_size: 151936,
      tie_word_embeddings: false,
      max_position_embeddings: 40960,
    });
    await setReactInput(page, 'config.json 内容', customConfig);
    await clickVisibleButton(page, '.view-container:not([hidden]) .btn', '解析并添加模型');
    await sleep(200);

    await clickVisibleButton(page, '.view-container:not([hidden]) .disclosure-toggle', '自定义 GPU：输入显存');
    await setReactInput(page, 'GPU 名称', 'E2E Card 96GB');
    await setReactInput(page, '显存 (GB)', '96');
    await setReactInput(page, '显存带宽 (GB/s)', '2000');
    await setReactInput(page, 'BF16 算力 (TFLOPS)', '500');
    await setReactInput(page, '单链路互联带宽 (GB/s)', '64');
    await setReactInput(page, '单机最大卡数', '8');
    await clickVisibleButton(page, '.view-container:not([hidden]) .btn', '添加并选用 GPU');
    await sleep(450);

    const customPlannerState = await page.evaluate(() => {
      const selects = [...document.querySelectorAll('.view-container:not([hidden]) select')];
      const modelSel = selects.find((s) => [...s.options].some((o) => o.value.startsWith('custom-m-')));
      const gpuSel = selects.find((s) => [...s.options].some((o) => o.value.startsWith('custom-g-')));
      return {
        modelVal: modelSel?.value || '',
        modelLabel: modelSel?.selectedOptions[0]?.textContent || '',
        gpuVal: gpuSel?.value || '',
        gpuLabel: gpuSel?.selectedOptions[0]?.textContent || '',
      };
    });
    assert.ok(customPlannerState.modelVal.startsWith('custom-m-'), `Custom model selected: ${JSON.stringify(customPlannerState)}`);
    assert.ok(customPlannerState.modelLabel.includes('E2E 自定义模型'));
    assert.ok(customPlannerState.gpuVal.startsWith('custom-g-'));
    assert.ok(customPlannerState.gpuLabel.includes('E2E Card 96GB'));
    pass('Custom model from pasted config.json and custom GPU added and selected');

    await sleep(300);
    const sharedUrl = page.url();
    assert.ok(sharedUrl.includes('cm=') && sharedUrl.includes('cg='), `Share URL encodes custom specs: ${sharedUrl}`);

    // Open shared URL in an isolated browser context (no localStorage / custom state).
    const isolatedCtx = await browser.createBrowserContext();
    const sharePage = await isolatedCtx.newPage();
    // Fresh context has no localStorage lang preference; pin zh so label assertions are locale-independent.
    await sharePage.evaluateOnNewDocument(() => {
      try {
        localStorage.setItem('kvlens.lang', 'zh');
      } catch {
        // Ignore restricted storage contexts.
      }
    });
    await sharePage.goto(sharedUrl, { waitUntil: 'domcontentloaded' });
    await sharePage.waitForSelector('.view-container:not([hidden]) .hero-figure');
    const restored = await sharePage.evaluate(() => {
      const active = document.querySelector('.view-container:not([hidden])');
      const selects = [...active.querySelectorAll('select')];
      const modelSel = selects.find((s) => [...s.options].some((o) => o.value.startsWith('custom-m-')));
      const gpuSel = selects.find((s) => [...s.options].some((o) => o.value.startsWith('custom-g-')));
      return {
        tab: document.querySelector('.nav-tab.is-active')?.textContent.trim(),
        modelLabel: modelSel?.selectedOptions[0]?.textContent || '',
        modelLayersHint: modelSel?.value || '',
        gpuLabel: gpuSel?.selectedOptions[0]?.textContent || '',
      };
    });
    assert.equal(restored.tab, '选型计算器');
    assert.ok(restored.modelLabel.includes('E2E 自定义模型'), `Custom model restored from URL: ${restored.modelLabel}`);
    assert.ok(restored.gpuLabel.includes('E2E Card 96GB'), `Custom GPU restored from URL: ${restored.gpuLabel}`);

    // Backwards-compatible bare tab URLs.
    await sharePage.goto(pageUrl(effectiveBase, '?tab=benchmark'), { waitUntil: 'domcontentloaded' });
    await sleep(200);
    assert.equal(
      await sharePage.$eval('.view-container:not([hidden]) h1', (el) => el.textContent.trim()),
      '实测校准与报告导入',
    );
    await isolatedCtx.close();
    pass('URL full-config sharing restores custom model/GPU in isolated context and ?tab= stays compatible');

    // ---------- 7. Example report library dropdown & fingerprint non-bleeding ----------
    await page.click('.main-nav .nav-tab:nth-child(3)');
    await sleep(200);
    await page.select('.view-container:not([hidden]) .example-picker-block select', 'mi300x-qwen3-30b-openloop');
    await sleep(400);
    const exOpen = await page.evaluate(() => {
      const root = document.querySelector('.view-container:not([hidden])');
      return {
        model: root.querySelector('.report-summary-block')?.innerText || '',
        badges: [...root.querySelectorAll('.report-badges .badge')].map((e) => e.textContent.trim()),
        body: root.innerText,
      };
    });
    assert.ok(exOpen.model.includes('Qwen3-30B-A3B'), `Open-loop MI300X example loaded: ${exOpen.model}`);
    assert.ok(exOpen.badges.some((b) => b.includes('合成示例数据')));
    assert.ok(exOpen.badges.includes('开环压测'));

    await page.select('.view-container:not([hidden]) .example-picker-block select', 'b200-deepseek-r1-closed');
    await sleep(400);
    const exB200 = await page.evaluate(() => {
      const root = document.querySelector('.view-container:not([hidden])');
      return {
        model: root.querySelector('.report-summary-block')?.innerText || '',
        badges: [...root.querySelectorAll('.report-badges .badge')].map((e) => e.textContent.trim()),
      };
    });
    assert.ok(exB200.model.includes('DeepSeek-R1'));
    assert.ok(exB200.model.includes('B200'));
    assert.ok(!exB200.badges.includes('当前目标指纹已有校准档案'), 'L40S calibration profile must not attach to B200 TP=8');

    await page.click('.main-nav .nav-tab:nth-child(2)');
    await sleep(250);
    const plannerAfterExample = await page.evaluate(() => {
      const root = document.querySelector('.view-container:not([hidden])');
      return {
        badges: [...root.querySelectorAll('.badge')].map((e) => e.textContent.trim()),
        body: root.innerText,
      };
    });
    assert.ok(!plannerAfterExample.badges.includes('已应用实测校准参数'), 'B200 TP=8 planner not calibrated by L40S profile');
    assert.ok(plannerAfterExample.body.includes('NVIDIA') || plannerAfterExample.body.includes('B200'));
    pass('Example report library dropdown loads different topologies and profiles do not cross-bleed');

    // ---------- 8. Bilingual switch & responsive overflow checks ----------
    await page.evaluate(() => {
      const en = [...document.querySelectorAll('.lang-switch .seg-item')].find((b) => b.textContent.trim() === 'EN');
      en.click();
    });
    await sleep(150);
    const enLabels = await page.evaluate(() => ({
      share: [...document.querySelectorAll('.topbar-actions .btn')].map((b) => b.textContent.trim()),
      h1: document.querySelector('.view-container:not([hidden]) h1')?.textContent,
    }));
    assert.ok(enLabels.share.includes('Share link'), `EN share button label: ${JSON.stringify(enLabels)}`);
    await page.evaluate(() => {
      const zh = [...document.querySelectorAll('.lang-switch .seg-item')].find((b) => b.textContent.trim() === '中文');
      zh.click();
    });
    await page.evaluate(() => localStorage.removeItem('kvlens.calibrationProfiles'));
    pass('Bilingual switch updates new share and calibration UI strings');

    const overflowReport = [];
    for (const width of [375, 768, 1280, 1920]) {
      await page.setViewport({ width, height: 900 });
      for (const tabParam of ['', '?tab=planner', '?tab=benchmark']) {
        await page.goto(pageUrl(effectiveBase, tabParam), { waitUntil: 'domcontentloaded' });
        await sleep(350);
        if (tabParam === '?tab=benchmark') {
          await clickVisibleButton(page, '.view-container:not([hidden]) .btn', '加载合成示例');
          await sleep(150);
        }
        const m = await page.evaluate(() => {
          const docW = document.documentElement.scrollWidth;
          const winW = window.innerWidth;
          const spills = [];
          for (const el of document.querySelectorAll('body *')) {
            if (el.closest('[aria-hidden="true"]')) continue;
            const cs = getComputedStyle(el);
            if (cs.display === 'none' || cs.visibility === 'hidden') continue;
            const r = el.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) continue;
            let p = el.parentElement;
            let insideScroll = false;
            while (p && p !== document.body) {
              const pcs = getComputedStyle(p);
              if (/(auto|scroll|hidden|clip)/.test(pcs.overflowX)) {
                insideScroll = true;
                break;
              }
              p = p.parentElement;
            }
            if (!insideScroll && (r.right > winW + 2 || r.left < -2)) {
              spills.push(`${el.tagName}.${String(el.className).slice(0, 40)} right=${Math.round(r.right)}`);
              if (spills.length >= 5) break;
            }
          }
          return { docW, winW, spills };
        });
        overflowReport.push({ width, tab: tabParam || 'simulator', ...m });
      }
    }
    const badOverflow = overflowReport.filter((r) => r.docW > r.winW + 1 || r.spills.length > 0);
    if (badOverflow.length > 0) {
      console.error('Overflow details:', JSON.stringify(badOverflow, null, 2));
    }
    assert.equal(badOverflow.length, 0, 'No responsive overflow at 375/768/1280/1920 across all 3 tabs');
    pass('Responsive layout has zero horizontal overflow at 375/768/1280/1920');

    const fatalConsoleErrors = summary.consoleErrors.filter(
      (e) => !e.includes('net::ERR_') || !e.includes('favicon'),
    );
    assert.equal(fatalConsoleErrors.length, 0, `No browser console errors: ${fatalConsoleErrors.join(' | ')}`);
    pass('Zero uncaught browser console errors');

    console.log(`\nE2E ALL GREEN: ${summary.passed.length} groups passed.`);
  } catch (err) {
    console.error('\nE2E FAILED:', err?.stack || err);
    if (summary.consoleErrors.length > 0) {
      console.error('Browser console errors:\n' + summary.consoleErrors.slice(0, 10).join('\n'));
    }
    throw err;
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (preview?.child) preview.child.kill('SIGTERM');
    mock.server.close();
    if (process.env.E2E_KEEP_ARTIFACTS !== '1') {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } else {
      console.log(`Artifacts kept at: ${tmpDir}`);
    }
  }
}

main().catch(() => {
  process.exit(1);
});
