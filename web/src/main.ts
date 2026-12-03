import "./style.css";
import { createPad } from "./draw";
import { loadManifest, loadSnapshot, type Manifest } from "./model";
import { forward, type Activations, type Weights } from "./net";
import { prepare } from "./preprocess";
import { compactText, drawDots, drawPixels, messageFor, percent, renderBars } from "./view";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const PAD = 280;

async function start() {
  const base = import.meta.env.BASE_URL + "model/";
  const manifest: Manifest = await loadManifest(base + "manifest.json");
  let index = manifest.snapshots.length - 1;
  let weights: Weights = await loadSnapshot(manifest, index, base);
  let ink: Float32Array | null = null;

  const bars = $<HTMLOListElement>("bars");
  for (let d = 0; d < 10; d++) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="digit">${d}</span><span class="track"><span class="fill"></span><span class="cutoff"></span></span>`;
    bars.appendChild(li);
  }

  function render() {
    const snap = manifest.snapshots[index];
    const prepared = ink ? prepare(ink, PAD, PAD) : null;
    const result: Activations | null = prepared ? forward(weights, prepared.input) : null;
    drawPixels($("seen") as HTMLCanvasElement, prepared ? prepared.pixels : null);
    drawDots($("l1") as HTMLCanvasElement, result ? result.h1 : null, 16);
    drawDots($("l2") as HTMLCanvasElement, result ? result.h2 : null, 16);
    const msg = messageFor(result, snap.threshold);
    renderBars(bars, result ? result.probs : null, snap.threshold, msg.chosen);
    $("big").textContent = msg.big;
    $("small").textContent = msg.small;
    $("compact").textContent = compactText(msg);
    $("compact").classList.toggle("chosen", msg.chosen !== null);
    $("trainstats").textContent =
      `Step ${snap.step.toLocaleString("en-US")} · ${percent(snap.digit_accuracy)} of digits right · ${percent(snap.junk_caught)} of junk caught`;
  }

  const pad = createPad($("pad") as HTMLCanvasElement, (next) => {
    ink = next;
    render();
  });
  $("clear").addEventListener("click", () => pad.clear());

  const slider = $<HTMLInputElement>("slider");
  slider.max = String(manifest.snapshots.length - 1);
  slider.value = String(index);
  slider.addEventListener("input", async () => {
    const wanted = Number(slider.value);
    try {
      const w = await loadSnapshot(manifest, wanted, base);
      if (Number(slider.value) !== wanted) return; // a newer move won
      index = wanted;
      weights = w;
      render();
    } catch {
      $("status").textContent = "Could not load that stage of training.";
      $("status").hidden = false;
    }
  });

  $("status").hidden = true;
  $("stage").hidden = false;
  $("training").hidden = false;
  render();
}

start().catch((err) => {
  $("status").textContent = `Sorry, the network could not be loaded. ${err instanceof Error ? err.message : ""}`;
});
