import { ClientOnly, createFileRoute } from "@tanstack/react-router";
import { lazy, Suspense } from "react";

const Studio = lazy(() => import("@/components/studio/Studio"));

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "ESP32-S3 AI Studio — Natural-language washer control" },
      { name: "description", content: "Load a local language model, run it on your PC or an ESP32-S3, and see validated washing-machine settings on a 3D appliance." },
      { property: "og:title", content: "ESP32-S3 AI Studio" },
      { property: "og:description", content: "Real local model inference driving a 3D washing machine, on PC or ESP32-S3." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Index() {
  const fallback = <div className="min-h-screen bg-background" />;
  return (
    <ClientOnly fallback={fallback}>
      <Suspense fallback={fallback}>
        <Studio />
      </Suspense>
    </ClientOnly>
  );
}
