// PP-OCRv5 mobile. This module worker receives pixels only from the current tab.
import * as ort from "./pp/v1/ort.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
const progress = (message) => postMessage({ message });
async function binary(name, count, size) {
  const bytes = new Uint8Array(size);
  let next = 0,
    done = 0;
  async function load() {
    while (next < count) {
      const i = next++;
      const response = await fetch("./pp/v1/" + name + i + ".bin");
      if (!response.ok) throw Error("model unavailable");
      const chunk = new Uint8Array(await response.arrayBuffer());
      if (chunk.length !== Math.min(2000000, size - i * 2000000))
        throw Error("incomplete model");
      bytes.set(chunk, i * 2000000);
      progress("加载 " + name + " " + ++done + "/" + count);
    }
  }
  await Promise.all([load(), load(), load()]);
  return bytes;
}
async function init() {
  const options = { executionProviders: ["wasm"], enableCpuMemArena: false };
  ort.env.wasm.wasmBinary = await binary("wasm", 6, 11210254);
  const det = await ort.InferenceSession.create(
    await binary("det", 3, 4826518),
    options,
  );
  const rec = await ort.InferenceSession.create(
    await binary("rec", 9, 16534782),
    options,
  );
  const dict = await (await fetch("./pp/v1/dict.json")).json();
  return { det, rec, dict };
}
async function run(session, input, w, h) {
  const tensor = new ort.Tensor("float32", input, [1, 3, h, w]);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  return output[session.outputNames[0]];
}
// Connected text islands. Estimate each baseline independently to handle skew and perspective.
function regions(map, w, h) {
  const seen = new Uint8Array(w * h),
    q = new Int32Array(w * h),
    boxes = [];
  for (let k = 0; k < map.length; k++) {
    if (seen[k] || map[k] < 0.32) continue;
    let n = 1,
      l = w,
      r = 0,
      sx = 0,
      sy = 0,
      sxx = 0,
      sxy = 0,
      score = 0;
    seen[k] = 1;
    q[0] = k;
    for (let i = 0; i < n; i++) {
      const a = q[i],
        x = a % w,
        y = (a / w) | 0;
      l = Math.min(x, l);
      r = Math.max(x, r);
      sx += x;
      sy += y;
      sxx += x * x;
      sxy += x * y;
      score += map[a];
      for (const b of [a - 1, a + 1, a - w, a + w]) {
        if (
          b >= 0 &&
          b < w * h &&
          !seen[b] &&
          map[b] >= 0.32 &&
          Math.abs((b % w) - x) <= 1
        ) {
          seen[b] = 1;
          q[n++] = b;
        }
      }
    }
    if (n < 12 || r - l < 4 || score / n < 0.5) continue;
    let slope = (sxy - (sx * sy) / n) / (sxx - (sx * sx) / n);
    if (!isFinite(slope) || Math.abs(slope) > 0.5 || r - l < 18) slope = 0;
    const mid = (l + r) / 2;
    let top = h,
      bottom = -h;
    for (let i = 0; i < n; i++) {
      const y = Math.floor(q[i] / w) - ((q[i] % w) - mid) * slope;
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
    const height = bottom - top + 1;
    if (height < 3 || height > h * 0.22 || height > 2 * (r - l)) continue;
    const pad = height * 0.73;
    boxes.push({
      x: mid,
      y: (top + bottom) / 2,
      width: r - l + 2 * pad,
      height: height * 1.92,
      slope,
    });
  }
  return boxes
    .sort((a, b) => b.height * b.width - a.height * a.width)
    .slice(0, 84)
    .sort((a, b) => a.y - b.y);
}
function pixels(img, w, h, rect) {
  const n = w * h,
    data = new Float32Array(n * 3),
    p = img.data;
  const mean = [0.485, 0.456, 0.406],
    scale = [0.229, 0.224, 0.225];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const dx = ((x + 0.5) / w - 0.5) * rect.width,
        dy = ((y + 0.5) / h - 0.5) * rect.height;
      const u = Math.max(
        0,
        Math.min(
          img.width - 1,
          Math.floor((rect.x + dx - rect.slope * dy) * rect.sx),
        ),
      );
      const v = Math.max(
        0,
        Math.min(
          img.height - 1,
          Math.floor((rect.y + dy + rect.slope * dx) * rect.sy),
        ),
      );
      const i = 4 * (v * img.width + u);
      for (let c = 0; c < 3; c++) {
        const value = p[i + 2 - c] / 255;
        data[c * n + y * w + x] = rect.det
          ? (value - mean[c]) / scale[c]
          : 2 * value - 1;
      }
    }
  return data;
}
function decode(out, dict) {
  const width = out.dims.at(-1),
    p = out.data;
  if (width !== dict.length) throw Error("dictionary mismatch " + width);
  let text = "",
    score = 0,
    count = 0,
    last = 0;
  for (let i = 0; i < p.length; i += width) {
    let best = 0;
    for (let j = 1; j < width; j++) if (p[i + j] > p[i + best]) best = j;
    if (best && best !== last) {
      text += dict[best];
      score += p[i + best];
      count++;
    }
    last = best;
  }
  return { text: text.trim(), confidence: score / (count || 1) };
}
let sessions;
onmessage = async ({ data: img }) => {
  try {
    sessions ??= init();
    const { det, rec, dict } = await sessions;
    const ratio = 960 / Math.max(img.width, img.height);
    const round = (n) => Math.max(32, Math.round((n * ratio) / 32) * 32);
    const w = round(img.width),
      h = round(img.height),
      sx = img.width / w,
      sy = img.height / h;
    progress("定位文字与倾斜角度");
    const map = await run(
      det,
      pixels(img, w, h, {
        x: w / 2,
        y: h / 2,
        width: w,
        height: h,
        slope: 0,
        sx,
        sy,
        det: true,
      }),
      w,
      h,
    );
    const boxes = regions(map.data, w, h);
    const rows = [];
    let table,
      insurance = false,
      stamp = "";
    for (const [i, b] of boxes.entries()) {
      if (table) {
        // On a water form the right-hand information panel is outside
        // the main table. Ignore instructions and the customer block.
        const dy = (b.y - table.y) / table.height;
        if (
          b.x > table.x + table.width * 0.86 ||
          (dy > 1.45 && dy < 3.3) ||
          (dy > 12 &&
            b.width < table.width * 0.23 &&
            b.x < table.x + table.width * 0.35)
        )
          continue;
      }
      progress("分区识别 " + (i + 1) + "/" + boxes.length);
      const rw = Math.max(
        32,
        Math.min(
          960,
          Math.round((48 * b.width * sx) / (b.height * sy) / 4) * 4,
        ),
      );
      const out = await run(rec, pixels(img, rw, 48, { ...b, sx, sy }), rw, 48);
      const token = decode(out, dict);
      if (token.text.replace(/\s/g, "").includes("国民健康保険料"))
        insurance = true;
      if (
        i < 10 &&
        b.width > w * 0.25 &&
        /水道料金|下水道使用料/.test(token.text.replace(/\s/g, ""))
      )
        table = b;
      if (
        (table || (insurance && b.y > h / 2)) &&
        token.confidence > 0.86 &&
        /^['’]?\d{2}[./-]\d{2}[./-]?\d{2}$/.test(token.text.normalize("NFKC"))
      ) {
        let red = 0,
          n = 0;
        for (
          let y = Math.floor((b.y - b.height * 0.36) * sy);
          y < (b.y + b.height * 0.36) * sy;
          y += 2
        )
          for (
            let x = Math.floor((b.x - b.width * 0.44) * sx);
            x < (b.x + b.width * 0.44) * sx;
            x += 2
          ) {
            const k = (y * img.width + x) * 4,
              p = img.data;
            if (p[k] - p[k + 1] > 16 && p[k + 1] - p[k + 2] < 18) red++;
            n++;
          }
        if (red > n * 0.1)
          stamp = stamp ? "ambiguous" : token.text.normalize("NFKC");
      }
      if (token.text && token.confidence >= 0.56) rows.push({ ...b, ...token });
    }
    // Group labels and amounts by their projected baseline, not by reading order alone.
    const slopes = rows
      .filter((b) => b.width > b.height * 3)
      .map((b) => b.slope)
      .sort((a, b) => a - b);
    const slope = slopes[Math.floor(slopes.length / 2)] || 0;
    const lines = [];
    for (const b of rows) {
      const y = b.y - b.x * slope;
      let line = lines.find(
        (l) => Math.abs(y - l.y) < Math.min(l.size, b.height) * 0.48,
      );
      if (!line) {
        line = { y, size: b.height, parts: [] };
        lines.push(line);
      }
      line.parts.push(b);
    }
    postMessage({
      stamp,
      text: lines
        .sort((a, b) => a.y - b.y)
        .map((l) =>
          l.parts
            .sort((a, b) => a.x - b.x)
            .map((b) => b.text)
            .join(" "),
        )
        .join("\n"),
    });
  } catch (e) {
    postMessage({ error: String(e) });
  }
};
