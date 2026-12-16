import { useEffect, useRef, useState } from "react";
import { frameUrl } from "@/lib/api";
import styles from "./CameraFeed.module.css";

const GAP_MS = 80;

/** Live picture, drawn frame by frame. Pauses while the window is hidden. */
export default function CameraFeed({ id, label, active }: { id: string; label: string; active: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    if (!active) {
      setShown(false);
      return;
    }
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const ctrl = new AbortController();

    const next = async () => {
      let wait = GAP_MS;
      if (!document.hidden) {
        try {
          const res = await fetch(frameUrl(id), { cache: "no-store", signal: ctrl.signal });
          if (res.status === 200) {
            const img = await createImageBitmap(await res.blob());
            const c = canvas.current;
            if (c && !stop) {
              if (c.width !== img.width || c.height !== img.height) {
                c.width = img.width;
                c.height = img.height;
              }
              c.getContext("2d")?.drawImage(img, 0, 0);
              setShown(true);
            }
            img.close();
          } else wait = 700;
        } catch {
          wait = 1500;
        }
      } else wait = 500;
      if (!stop) timer = setTimeout(next, wait);
    };
    void next();
    return () => {
      stop = true;
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [id, active]);

  return (
    <canvas
      ref={canvas}
      className={styles.feed}
      data-shown={shown}
      role="img"
      aria-label={active ? `Live picture from ${label}` : `${label}, no picture`}
    />
  );
}
