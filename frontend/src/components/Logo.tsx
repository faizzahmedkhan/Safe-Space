/** The SafeSpace shield, the same shape as the app icon. */
export default function Logo({ size = 24 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M12 2.6 20.6 5.7v7.2L12 21.6 3.4 12.9V5.7z" stroke="currentColor" strokeWidth="2.3" />
      <circle cx="12" cy="10.8" r="2.5" fill="currentColor" />
    </svg>
  );
}
