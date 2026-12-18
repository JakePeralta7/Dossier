import { type ReactNode, useState } from "react";

export interface FaceThumbProps {
  /** Thumbnail URL; null/undefined renders the fallback without a request. */
  src: string | null | undefined;
  /** Alt text; "" for decorative thumbnails. */
  alt: string;
  /** Fallback content (icon) shown when src is missing or the image fails. */
  fallback: ReactNode;
  /** Classes for the rendered <img>. */
  className?: string;
  /** Classes for the fallback wrapper. */
  fallbackClassName?: string;
  /** Forwarded loading hint. */
  loading?: "lazy" | "eager";
}

export function FaceThumb({
  src,
  alt,
  fallback,
  className = "h-full w-full object-cover",
  fallbackClassName = "flex h-full w-full items-center justify-center bg-bg-muted text-fg-subtle",
  loading,
}: FaceThumbProps) {
  const [failed, setFailed] = useState(false);
  if (!src || failed) return <span className={fallbackClassName}>{fallback}</span>;
  return (
    <img
      src={src}
      alt={alt}
      loading={loading}
      className={className}
      onError={() => setFailed(true)}
    />
  );
}
