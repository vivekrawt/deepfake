import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Praman AI — Verify what is real.",
  description: "Praman AI helps detect AI-generated and deepfake images using machine learning-based analysis.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased bg-slate-950 text-white min-h-screen flex flex-col`}
      >
        <header className="border-b border-white/10 shrink-0">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
            <div className="flex items-center justify-between h-16">
              <div className="flex gap-4">
                <a href="/" className="font-bold text-xl text-blue-500 tracking-wide">Praman AI</a>
              </div>
              <nav className="flex gap-6 text-sm font-medium text-slate-300">
                <a href="/detect" className="hover:text-white transition">Detect</a>
                <a href="/about" className="hover:text-white transition">About</a>
                <a href="/tech" className="hover:text-white transition">Technology</a>
                <a href="/contact" className="hover:text-white transition">Contact</a>
              </nav>
            </div>
          </div>
        </header>
        <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 lg:p-8">
          {children}
        </main>
        <footer className="shrink-0 border-t border-white/10 py-8 text-center text-sm text-slate-400">
          <p>&copy; {new Date().getFullYear()} Praman AI. Proof-of-concept AI detector.</p>
        </footer>
      </body>
    </html>
  );
}
