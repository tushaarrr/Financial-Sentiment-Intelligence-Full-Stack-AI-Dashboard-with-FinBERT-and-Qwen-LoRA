import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Financial Sentiment Intelligence",
  description: "Full-stack AI dashboard for financial news sentiment analysis."
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">{children}</body>
    </html>
  );
}
