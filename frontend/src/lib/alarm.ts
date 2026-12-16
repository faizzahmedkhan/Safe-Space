// Two-tone alarm, made in the browser so there is no sound file to lose.
let ctx: AudioContext | null = null;

function audio(): AudioContext {
  ctx ??= new AudioContext();
  return ctx;
}

/** Browsers only allow sound after the person has clicked something. */
export function unlockAudio() {
  const a = audio();
  if (a.state === "suspended") void a.resume();
}

export function playAlarm() {
  const a = audio();
  if (a.state !== "running") return void a.resume();
  [784, 587, 784, 587].forEach((freq, i) => {
    const t = a.currentTime + i * 0.24;
    const osc = a.createOscillator();
    const gain = a.createGain();
    osc.type = "triangle";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.exponentialRampToValueAtTime(0.35, t + 0.02);
    gain.gain.setValueAtTime(0.35, t + 0.16);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.22);
    osc.connect(gain).connect(a.destination);
    osc.start(t);
    osc.stop(t + 0.23);
  });
}
