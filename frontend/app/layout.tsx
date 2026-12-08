import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Secure Knowledge Assistant",
  description: "Ask questions over your authorized documents",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}