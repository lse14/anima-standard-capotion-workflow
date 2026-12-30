import { useEffect, useRef, useState } from "react";

import { translate, type UiLanguage } from "../i18n";
import { Icon } from "./Icon";

type ReviewImageProps = { src: string; path: string; language: UiLanguage };

export function ReviewImage({ src, path, language }: ReviewImageProps) {
  const t = (key: string) => translate(language, key, { path });
  const figure = useRef<HTMLElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [nearby, setNearby] = useState(() => !("IntersectionObserver" in window));
  const [failed, setFailed] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [actualSize, setActualSize] = useState(false);

  // Native lazy loading starts downloads but keeps old images mounted.
  // Release off-screen originals while preserving the row's layout.
  useEffect(() => {
    if (!figure.current || !("IntersectionObserver" in window)) return;
    const observer = new IntersectionObserver(([entry]) => setNearby(entry.isIntersecting), {
      rootMargin: "260px 0px",
    });
    observer.observe(figure.current);
    return () => observer.disconnect();
  }, []);

  return <figure ref={figure} className="review-preview">
    {failed ? <figcaption>
      <p>{t("countReviewPreviewFailed")}</p>
      <button type="button" className="secondary" onClick={() => setFailed(false)}>{t("retryCountReview")}</button>
    </figcaption> : (nearby || expanded) && <button
      className="review-open-image" type="button" aria-haspopup="dialog" aria-label={t("countReviewZoom")}
      onClick={() => {
        setExpanded(true);
        dialog.current?.showModal();
      }}
    >
      <img src={src} alt={t("countReviewImageAlt")} loading="lazy" decoding="async" onError={() => setFailed(true)} />
      <span><Icon name="search" size={17} /></span>
    </button>}
    <dialog ref={dialog} className="review-viewer" aria-label={t("countReviewImageAlt")} onClose={() => {
      setExpanded(false);
      setActualSize(false);
    }}>
      {expanded && <>
        <header>
          <code title={path}>{path}</code>
          <button className="secondary" type="button" onClick={() => setActualSize(value => !value)}>
            {t(actualSize ? "countReviewFit" : "countReviewActualSize")}
          </button>
          <button type="button" onClick={() => dialog.current?.close()}>{t("countReviewClose")}</button>
        </header>
        <div className={actualSize ? "actual" : "fit"} tabIndex={0}>
          <img src={src} alt={t("countReviewImageAlt")} decoding="async" />
        </div>
      </>}
    </dialog>
  </figure>;
}
