import "./style.css";
import { createPad, PAD_SIZE, type Pad } from "./draw";
import { createExamples, exampleCaption } from "./examples";
import { createLatest } from "./latest";
import { loadManifest, loadSnapshot, type Manifest } from "./model";
import { createDiagram, type Links } from "./diagram";
import { forward, type Weights } from "./net";
import { prepare } from "./preprocess";
import { replayNext, replayStart } from "./replay";
import { hiddenLinks, inputLinks, largestWeights, outputLinks } from "./signals";
import { buildBars, compactText, messageFor, renderBars, trainingText, type Answer } from "./view";

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const IDLE_LINES = 300; // per layer pair, on a blank pad
const REPLAY_MS = 700;
const NOTE_MS = 5000;

const base = import.meta.env.BASE_URL + "model/";
const bars = $<HTMLOListElement>("bars");
const slider = $<HTMLInputElement>("slider");
const playButton = $<HTMLButtonElement>("play");
const note = $("example-note");
const errorBox = $("error");

buildBars(bars);
const diagram = createDiagram($<HTMLCanvasElement>("net"), Array.from(document.querySelectorAll<HTMLElement>(".diagram-captions .caption")));

// The faint mesh of each snapshot's largest weights, worked out once per snapshot.
const idleCache = new WeakMap<Weights, Links>();
function idleFor(weights: Weights): Links {
  let idle = idleCache.get(weights);
  if (!idle) {
    idle = {
      input: largestWeights(weights[0], IDLE_LINES),
      hidden: largestWeights(weights[1], IDLE_LINES),
      output: largestWeights(weights[2], IDLE_LINES),
    };
    idleCache.set(weights, idle);
  }
  return idle;
}

// ---- Messages ----

let announced = "";
function announce(answer: Answer) {
  // The one live region: updated only when a change is finished, so drawing doesn't chatter.
  if (answer.said !== announced) {
    announced = answer.said;
    $("said").textContent = announced;
  }
}
// While a wave carries a new result to the outputs, the old answer is dimmed, not left standing.
function dimAnswer() {
  $("answer").toggleAttribute("data-pending", true);
  $("compact").toggleAttribute("data-pending", true);
}
function showAnswer(answer: Answer) {
  $("answer").toggleAttribute("data-pending", false);
  $("compact").toggleAttribute("data-pending", false);
  $("answer").dataset.state = answer.state;
  $("big").textContent = answer.big;
  $("small").textContent = answer.small;
  const compact = compactText(answer);
  $("compact").dataset.state = answer.state;
  $("compact-mark").textContent = compact.mark;
  $("compact-note").textContent = compact.note;
}

// Only the latest action that can fail (a training step or an example) may show or clear the error.
const errorOwner = createLatest();
function showError(text: string) {
  errorBox.setAttribute("role", "alert");
  errorBox.textContent = text;
  errorBox.hidden = false;
}
function clearError() {
  errorBox.hidden = true;
  errorBox.removeAttribute("role");
  errorBox.textContent = "";
}

let noteTimers: number[] = [];
function showNote(text: string) {
  hideNote();
  note.textContent = text;
  note.hidden = false;
  noteTimers = [
    window.setTimeout(() => note.classList.add("fading"), NOTE_MS),
    window.setTimeout(hideNote, NOTE_MS + 400),
  ];
}
function hideNote() {
  noteTimers.forEach((t) => clearTimeout(t));
  noteTimers = [];
  note.hidden = true;
  note.classList.remove("fading");
}

// ---- The page, once the network has loaded ----

async function start() {
  const manifest: Manifest = await loadManifest(base + "manifest.json");
  const count = manifest.snapshots.length;
  const lastStep = manifest.snapshots[count - 1].step;
  let index = count - 1;
  let weights: Weights = await loadSnapshot(manifest, index, base);
  let ink: Float32Array | null = null;

  // finished: a lifted pointer, Clear, an example or a training step. Those are announced and,
  // when there is a drawing, play the wave; frames mid-stroke are drawn directly.
  function render(finished: boolean) {
    const snap = manifest.snapshots[index];
    const prepared = ink ? prepare(ink, PAD_SIZE, PAD_SIZE) : null;
    const result = prepared ? forward(weights, prepared.input) : null;
    const answer = messageFor(result, snap.threshold);
    if (finished) announce(answer);
    renderBars(bars, result ? result.probs : null);
    const waving = diagram.show(
      {
        pixels: prepared ? prepared.pixels : null,
        h1: result ? result.h1 : null,
        h2: result ? result.h2 : null,
        probs: result ? result.probs : null,
        winner: answer.chosen,
        threshold: snap.threshold,
        links:
          prepared && result
            ? {
                input: inputLinks(weights[0], prepared.pixels, result.h1),
                hidden: hiddenLinks(weights[1], result.h1),
                output: outputLinks(weights[2], result.h2, answer.chosen),
              }
            : null,
        idle: idleFor(weights),
      },
      finished && result !== null,
      () => showAnswer(answer),
    );
    if (waving) dimAnswer();
    const text = trainingText(snap, lastStep);
    $("train-step").textContent = text.step;
    $("train-digits").textContent = text.digits;
    $("train-junk").textContent = text.junk;
  }

  const pad: Pad = createPad(
    $("pad") as HTMLCanvasElement,
    (next, done) => {
      ink = next;
      render(done);
    },
    () => {
      exampleRequest.cancel(); // a new stroke wins over an example still loading
      hideNote(); // drawing over an example makes it no longer that example
    },
  );

  // ---- Examples ----
  const examples = createExamples(base + "fixtures.json");
  const exampleRequest = createLatest(); // Clear or a new stroke cancels a load in flight
  async function showExample(): Promise<void> {
    const mine = exampleRequest.claim();
    const owner = errorOwner.claim();
    try {
      const f = await examples.next();
      if (!exampleRequest.isCurrent(mine)) return;
      if (errorOwner.isCurrent(owner)) clearError();
      pad.paint(Float32Array.from(f.pixels), 28);
      showNote(exampleCaption(f.label));
    } catch {
      if (exampleRequest.isCurrent(mine) && errorOwner.isCurrent(owner))
        showError("Couldn’t load the examples. Check your connection and try again.");
    }
  }

  // ---- Training slider ----
  function syncSlider() {
    const value = Number(slider.value);
    slider.setAttribute("aria-valuetext", trainingText(manifest.snapshots[value], lastStep).step);
    slider.style.setProperty("--fill", `${(value / Math.max(1, count - 1)) * 100}%`);
  }

  // Load and show one snapshot, if stillWanted() holds when it arrives (a newer slider move, or a
  // pause, makes it stale: then it changes nothing). finished: announce it and play the wave (a
  // released slider or a replay step); otherwise draw directly (dragging). False if not shown.
  async function goTo(wanted: number, finished: boolean, stillWanted: () => boolean): Promise<boolean> {
    const owner = errorOwner.claim();
    try {
      const w = await loadSnapshot(manifest, wanted, base);
      if (!stillWanted()) return false;
      index = wanted;
      weights = w;
      if (errorOwner.isCurrent(owner)) clearError();
      render(finished);
      return true;
    } catch {
      if (!stillWanted()) return false;
      slider.value = String(index); // back to the step actually shown
      syncSlider();
      if (errorOwner.isCurrent(owner)) showError("Couldn’t load that training step. Check your connection and try again.");
      return false;
    }
  }

  // ---- Replay ----
  let run = 0; // bumped to cancel a running replay
  function setPlaying(on: boolean) {
    playButton.toggleAttribute("data-playing", on);
    playButton.setAttribute("aria-label", on ? "Pause" : "Replay training");
  }
  // After a pause nothing from the replay lands: its steps check `run`. Unless a hand on the slider
  // caused the pause, the slider goes back to the step actually shown.
  function pause(revert = true) {
    run++;
    setPlaying(false);
    if (revert && Number(slider.value) !== index) {
      slider.value = String(index);
      syncSlider();
    }
  }
  async function play() {
    const mine = ++run;
    setPlaying(true);
    if (!ink || !prepare(ink, PAD_SIZE, PAD_SIZE)) await showExample();
    for (let i: number | null = replayStart(index, count); i !== null; i = replayNext(i, count)) {
      if (mine !== run) return;
      const started = performance.now();
      slider.value = String(i);
      syncSlider();
      const step = i;
      if (!(await goTo(step, true, () => mine === run && Number(slider.value) === step)) || mine !== run) break;
      const next = replayNext(i, count);
      if (next === null) break;
      loadSnapshot(manifest, next, base).catch(() => {}); // fetch ahead while this step shows
      await new Promise((r) => setTimeout(r, Math.max(0, REPLAY_MS - (performance.now() - started))));
    }
    if (mine === run) pause();
  }

  // ---- Wiring ----
  $("clear").addEventListener("click", () => {
    exampleRequest.cancel(); // Clear wins over an example still loading
    hideNote();
    pad.clear();
  });
  $("example").addEventListener("click", showExample);
  playButton.addEventListener("click", () => (playButton.hasAttribute("data-playing") ? pause() : play()));
  slider.max = String(count - 1);
  slider.value = String(index);
  syncSlider();
  // Dragging draws each step directly; letting go (or a key press, which also fires change) plays
  // the wave once and announces the result.
  const moveTo = (finished: boolean) => {
    pause(false); // a hand on the slider stops the replay
    syncSlider();
    const wanted = Number(slider.value);
    goTo(wanted, finished, () => Number(slider.value) === wanted);
  };
  slider.addEventListener("input", () => moveTo(false));
  slider.addEventListener("change", () => moveTo(true));

  for (const id of ["clear", "example", "play", "slider"]) ($(id) as HTMLButtonElement).disabled = false;
  render(false);
}

start().catch(() => {
  $("small").textContent = "Couldn’t load the network.";
  showError("Couldn’t load the network. Check your connection and try again.");
});
