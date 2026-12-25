// What breed is it? The photo is read, shrunk and judged on this device.

const $ = (id) => document.getElementById(id);
const SIZE = 224; // the model's picture size
const GRID = 7; // its evidence map is 7 by 7

let breeds, temperature, limit;
let current = null; // the answer on screen
let asked = 0; // number of the newest photo, so late answers to older ones are dropped
let worker, modelReady = false;

const percent = (share) => (share > 0.995 ? "over 99%" : share < 0.01 ? "under 1%" : `${Math.round(share * 100)}%`);
const withA = (name) => `${/^[AEIOU]/.test(name) ? "an" : "a"} ${name}`;

function chances(scores) {
  const top = Math.max(...scores);
  const parts = Array.from(scores, (s) => Math.exp((s - top) / temperature));
  const sum = parts.reduce((a, b) => a + b, 0);
  return parts.map((p) => p / sum);
}

/* ---------- showing an answer ---------- */

function showPhoto(url, width, height, alt) {
  const photo = $("photo");
  photo.src = url;
  photo.alt = alt;
  const frame = $("frame");
  frame.style.aspectRatio = `${width} / ${height}`;
  const box = $("drop").getBoundingClientRect();
  const wide = width / height > box.width / box.height;
  frame.style.width = wide ? "100%" : "auto";
  frame.style.height = wide ? "auto" : "100%";
}

/** result: { scores, maps: breed number -> 49 values, actual: breed name, null for no pet, undefined if unknown } */
function showAnswer(result) {
  const chance = chances(result.scores);
  const best = chance.map((c, i) => [c, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const [sure, first] = best[0];
  const name = breeds[first].name;
  const named = sure >= limit;
  current = { ...result, first };

  $("breed").textContent = named ? name : "Not sure";
  let text;
  if (!named) {
    text = result.actual === null ? "Right not to guess: there is no pet in this photo." : "It may be a breed I don’t know, a mix, or not a cat or dog. These are the closest.";
  } else {
    text = `The model is ${percent(sure)} sure.`;
    if (result.actual === name) text += " It’s right.";
    else if (result.actual) text += ` It’s wrong: this is ${withA(result.actual)}.`;
    else if (breeds[first].right < 0.8) text += ` But it only recognises ${percent(breeds[first].right)} of this breed, so check.`;
  }
  $("sure").textContent = text;

  $("guesses").replaceChildren(
    ...best.map(([c, i]) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.breed = i;
      const label = document.createElement("span");
      label.className = "name";
      label.textContent = breeds[i].name;
      const value = document.createElement("span");
      value.textContent = percent(c);
      button.append(label, value);
      button.addEventListener("click", () => {
        $("look").checked = true;
        showEvidence(i);
      });
      requestAnimationFrame(() => requestAnimationFrame(() => button.style.setProperty("--chance", c)));
      return button;
    }),
  );
  showEvidence(first);
}

let front = "shade-a";

/** Darkens the parts of the photo that did not point to this breed. */
function showEvidence(breed) {
  current.breed = breed;
  for (const b of $("guesses").children) b.setAttribute("aria-pressed", String(+b.dataset.breed === breed));
  const on = $("look").checked;
  if (!on) {
    $(front).classList.remove("on");
    $("hint").textContent = "";
    return;
  }
  const map = current.maps[breed];
  const top = Math.max(...map, 1e-6);
  const small = document.createElement("canvas");
  // One extra square on each side, so the edges aren't blended with nothing.
  small.width = small.height = GRID + 2;
  const pen = small.getContext("2d");
  const pixels = pen.createImageData(GRID + 2, GRID + 2);
  for (let y = 0; y < GRID + 2; y++) {
    for (let x = 0; x < GRID + 2; x++) {
      const at = Math.min(GRID - 1, Math.max(0, y - 1)) * GRID + Math.min(GRID - 1, Math.max(0, x - 1));
      const light = Math.min(1, Math.max(0, map[at]) / (top * 0.6));
      pixels.data[(y * (GRID + 2) + x) * 4 + 3] = 255 * 0.74 * (1 - light);
    }
  }
  pen.putImageData(pixels, 0, 0);

  const back = front === "shade-a" ? "shade-b" : "shade-a";
  const shade = $(back);
  shade.width = shade.height = 280;
  const paint = shade.getContext("2d");
  paint.imageSmoothingQuality = "high";
  const square = 280 / GRID;
  paint.drawImage(small, -square, -square, square * (GRID + 2), square * (GRID + 2));
  shade.classList.add("on");
  $(front).classList.remove("on");
  front = back;
  $("hint").textContent = `The bright parts point most to ${breeds[breed].name}.`;
}

function hideAnswer() {
  current = null;
  $("guesses").replaceChildren();
  $(front).classList.remove("on");
  $("hint").textContent = "";
}

/* ---------- your own photo ---------- */

/** Shrinks the photo by halves, which keeps detail the same way in every browser. */
function toPixels(image, width, height) {
  let from = image;
  let [w, h] = [width, height];
  while (w > SIZE * 2 || h > SIZE * 2) {
    const next = [w > SIZE * 2 ? Math.ceil(w / 2) : w, h > SIZE * 2 ? Math.ceil(h / 2) : h];
    from = redraw(from, w, h, ...next);
    [w, h] = next;
  }
  const last = redraw(from, w, h, SIZE, SIZE);
  const rgba = last.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, SIZE, SIZE).data;
  const rgb = new Uint8Array(SIZE * SIZE * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    rgb[j++] = rgba[i];
    rgb[j++] = rgba[i + 1];
    rgb[j++] = rgba[i + 2];
  }
  return rgb;
}

function redraw(source, w, h, toW, toH) {
  const canvas = document.createElement("canvas");
  canvas.width = toW;
  canvas.height = toH;
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.fillStyle = "#fff"; // behind see-through pictures
  pen.fillRect(0, 0, toW, toH);
  pen.imageSmoothingEnabled = true;
  pen.imageSmoothingQuality = "high";
  pen.drawImage(source, 0, 0, w, h, 0, 0, toW, toH);
  return canvas;
}

function getWorker() {
  if (worker) return worker;
  worker = new Worker("worker.js", { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.type === "progress" && !modelReady) {
      $("progress").value = data.share;
      $("loading-text").textContent = data.share < 1 ? `Getting the model, ${Math.round(data.share * 49)} of 49 MB. This happens once.` : "Starting the model…";
    } else if (data.type === "ready") {
      modelReady = true;
      $("loading").hidden = true;
    } else if (data.type === "answer") {
      modelReady = true;
      $("loading").hidden = true;
      waiting.get(data.id)?.resolve(data);
      waiting.delete(data.id);
    } else if (data.type === "failed") {
      console.error(data.message);
      $("loading").hidden = true;
      waiting.get(data.id)?.reject(new Error(data.message));
      waiting.delete(data.id);
    }
  };
  worker.onerror = () => {
    for (const w of waiting.values()) w.reject(new Error("The worker stopped"));
    waiting.clear();
    worker = undefined;
  };
  return worker;
}

const waiting = new Map();
function ask(pixels, id) {
  return new Promise((resolve, reject) => {
    waiting.set(id, { resolve, reject });
    getWorker().postMessage({ type: "photo", id, pixels }, [pixels.buffer]);
  });
}

let shownUrl;
async function usePhoto(file) {
  if (!file) return;
  const id = ++asked;
  $("problem").textContent = "";
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    URL.revokeObjectURL(url);
    $("problem").textContent = "This browser can’t open that file. Try a JPG or PNG photo.";
    return;
  }
  if (id !== asked) return URL.revokeObjectURL(url);
  if (shownUrl) URL.revokeObjectURL(shownUrl);
  shownUrl = url;
  markSample(-1);
  hideAnswer();
  showPhoto(url, image.naturalWidth, image.naturalHeight, "Your photo");
  $("breed").textContent = "Looking…";
  $("sure").textContent = "";
  if (!modelReady) {
    $("loading-text").textContent = "Getting the model…";
    $("loading").hidden = false;
  }
  try {
    const { scores, maps } = await ask(toPixels(image, image.naturalWidth, image.naturalHeight), id);
    if (id !== asked) return;
    const byBreed = breeds.map((_, i) => maps.subarray(i * GRID * GRID, (i + 1) * GRID * GRID));
    showAnswer({ scores, maps: byBreed });
  } catch {
    if (id !== asked) return;
    $("breed").textContent = "No answer";
    $("problem").textContent = "The model didn’t load. Check your connection, then choose the photo again.";
  }
}

function setUpPhotos() {
  const input = $("file");
  input.addEventListener("click", () => getWorker().postMessage({ type: "warm" })); // starts the download while you choose
  input.addEventListener("change", () => {
    usePhoto(input.files[0]);
    input.value = ""; // so the same photo can be chosen again
  });
  let depth = 0;
  const hasFile = (e) => e.dataTransfer?.types.includes("Files");
  addEventListener("dragenter", (e) => {
    if (!hasFile(e)) return;
    depth++;
    $("drop").classList.add("over");
  });
  addEventListener("dragleave", (e) => {
    if (hasFile(e) && --depth <= 0) $("drop").classList.remove("over");
  });
  addEventListener("dragover", (e) => hasFile(e) && e.preventDefault());
  addEventListener("drop", (e) => {
    if (!hasFile(e)) return;
    e.preventDefault();
    depth = 0;
    $("drop").classList.remove("over");
    usePhoto(e.dataTransfer.files[0]);
  });
  addEventListener("paste", (e) => usePhoto([...(e.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"))));
  $("look").addEventListener("change", () => current && showEvidence(current.breed));
}

/* ---------- samples and the chart ---------- */

const markSample = (n) => [...$("samples").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === n)));

function setUpSamples(samples) {
  const use = (n) => {
    const s = samples[n];
    asked++;
    $("problem").textContent = "";
    markSample(n);
    showPhoto(`samples/${s.file}`, ...s.size, s.breed ?? "Sunflowers in a field");
    showAnswer({ scores: s.scores, maps: s.maps, actual: s.breed });
  };
  samples.forEach((s, n) => {
    const button = document.createElement("button");
    button.type = "button";
    const image = document.createElement("img");
    image.src = `samples/${s.file}`;
    image.alt = s.breed ?? "Sunflowers";
    button.append(image);
    button.addEventListener("click", () => use(n));
    $("samples").append(button);
  });
  use(0);
}

function setUpChart() {
  const rows = [...breeds].sort((a, b) => b.right - a.right || a.name.localeCompare(b.name));
  $("chart").replaceChildren(
    ...rows.map((b) => {
      const li = document.createElement("li");
      li.dataset.kind = b.cat ? "cat" : "dog";
      const name = document.createElement("span");
      name.textContent = b.name;
      const bar = document.createElement("span");
      bar.className = "bar";
      const [low, high] = [Math.min(b.before, b.right), Math.max(b.before, b.right)];
      for (const [kind, left, right] of [["gain", low, 1 - high], ["before", b.before], ["now", b.right]]) {
        const i = document.createElement("i");
        i.className = kind;
        i.style.left = `${left * 100}%`;
        if (right !== undefined) i.style.right = `${right * 100}%`;
        bar.append(i);
      }
      const value = document.createElement("span");
      value.className = "value";
      value.textContent = `${Math.round(b.right * 100)}%`;
      const before = document.createElement("span");
      before.className = "hidden";
      before.textContent = `, ${Math.round(b.before * 100)}% in the first version`;
      value.append(before);
      li.title = `${b.name}: ${Math.round(b.before * 100)}% before, ${Math.round(b.right * 100)}% now`;
      li.append(name, bar, value);
      return li;
    }),
  );
  const tabs = document.querySelectorAll(".tabs button");
  for (const tab of tabs) {
    tab.addEventListener("click", () => {
      for (const t of tabs) t.setAttribute("aria-pressed", String(t === tab));
      for (const li of $("chart").children) li.hidden = tab.dataset.show !== "all" && li.dataset.kind !== tab.dataset.show;
    });
  }
}

async function start() {
  const [info, samples] = await Promise.all(["breeds", "samples"].map((n) => fetch(`model/${n}.json`).then((r) => r.json())));
  ({ breeds, temperature, limit } = info);
  setUpSamples(samples);
  setUpPhotos();
  setUpChart();
  document.documentElement.dataset.ready = "yes";
}

start().catch((error) => {
  console.error(error);
  $("problem").textContent = location.protocol === "file:" ? "Open this page through a local server. The README shows the command." : "The page didn’t load fully. Reload it to try again.";
});
