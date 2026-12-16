import { X } from "lucide-react";
import { useEffect, useId, useRef } from "react";
import styles from "./Dialog.module.css";

type Props = { open: boolean; title: string; onClose: () => void; children: React.ReactNode; locked?: boolean };

/** Native dialog: focus stays inside and Escape closes it, unless `locked`. */
export default function Dialog({ open, title, onClose, children, locked }: Props) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const d = ref.current;
    if (open && !d?.open) d?.showModal();
    if (!open && d?.open) d.close();
  }, [open]);
  return (
    <dialog
      ref={ref}
      aria-labelledby={id}
      onCancel={(e) => {
        e.preventDefault();
        if (!locked) onClose();
      }}
      onClose={() => open && onClose()}
    >
      {open && (
        <>
          <header className={styles.head}>
            <h2 id={id}>{title}</h2>
            <button type="button" onClick={onClose} disabled={locked} aria-label="Close">
              <X aria-hidden="true" size={20} />
            </button>
          </header>
          {children}
        </>
      )}
    </dialog>
  );
}
