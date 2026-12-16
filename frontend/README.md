# SafeSpace customer app

Next.js, exported as static files so the desktop app can bundle it.

```bash
npm install
npm run dev     # http://localhost:3000, needs the backend running
npm run build   # writes out/
```

- `src/lib/`: engine API, live state (`station.tsx`), alarm sound, dates, navigation
- `src/components/`: one component and one CSS module per part of the screen
- `src/app/globals.css`: colours, type and controls

**Design rules.** Surfaces are neutral grey so they never tint the video, in three clear
steps: page, panel, control. Blue means act here or waiting for you. Green, amber and red
follow safety signs (ISO 3864): all watched, a camera needs help, a possible fight. Normal
states stay quiet, so a problem stands out. Red fills are only for a fight going on now.
The font is Public Sans.
Text says what happened in plain words: no scores, thresholds or model names.
