export default function Home() {
  return (
    <div className="flex flex-col gap-24 py-12">
      {/* Hero Section */}
      <section className="text-center space-y-6 max-w-3xl mx-auto mt-12">
        <h1 className="text-5xl font-extrabold tracking-tight sm:text-6xl text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-cyan-300">
          Verify what is real with Praman AI
        </h1>
        <p className="text-xl text-slate-300 leading-relaxed">
          Upload an image and let Praman AI detect whether it is AI-generated, deepfake, or human/real. 
          <br/>AI-powered image authenticity detection for safer digital verification.
        </p>
        <div className="flex gap-4 justify-center pt-8">
          <a 
            href="/detect" 
            className="px-8 py-3 rounded-md bg-blue-600 hover:bg-blue-500 font-semibold text-white transition shadow-[0_0_15px_rgba(37,99,235,0.4)]"
          >
            Analyze Image
          </a>
          <a 
            href="#how-it-works" 
            className="px-8 py-3 rounded-md bg-transparent border border-slate-600 hover:bg-slate-800 font-semibold text-white transition"
          >
            How It Works
          </a>
        </div>
      </section>

      {/* How It Works Section */}
      <section id="how-it-works" className="max-w-4xl mx-auto space-y-8 w-full mt-12">
        <h2 className="text-3xl font-bold text-center">How It Works</h2>
        <div className="grid md:grid-cols-3 gap-8 text-center pt-6">
          <div className="bg-slate-900 p-6 rounded-lg border border-slate-800">
            <div className="text-blue-500 text-4xl mb-4 font-black">1</div>
            <h3 className="text-lg font-semibold mb-2">Upload an image</h3>
            <p className="text-slate-400 text-sm">Upload a JPG, PNG, or WEBP image you want to verify.</p>
          </div>
          <div className="bg-slate-900 p-6 rounded-lg border border-slate-800">
            <div className="text-blue-500 text-4xl mb-4 font-black">2</div>
            <h3 className="text-lg font-semibold mb-2">Pattern Analysis</h3>
            <p className="text-slate-400 text-sm">Praman uses the local Swin AI Image Detector to analyze images in your browser.</p>
          </div>
          <div className="bg-slate-900 p-6 rounded-lg border border-slate-800">
            <div className="text-blue-500 text-4xl mb-4 font-black">3</div>
            <h3 className="text-lg font-semibold mb-2">Get Prediction</h3>
            <p className="text-slate-400 text-sm">Get an AI-generated or real prediction using the configured 63% AI-probability threshold.</p>
          </div>
        </div>
      </section>

      {/* Why It Matters */}
      <section className="bg-slate-900/50 -mx-4 sm:-mx-6 lg:-mx-8 px-4 sm:px-6 lg:px-8 py-16 border-y border-white/5">
        <div className="max-w-4xl mx-auto">
          <h2 className="text-3xl font-bold mb-8 text-center">Why It Matters</h2>
          <div className="space-y-4 text-slate-300 text-lg leading-relaxed max-w-2xl mx-auto list-disc">
            <ul className="list-disc pl-6 space-y-2">
              <li>AI-generated images are increasing.</li>
              <li>Fake profiles and manipulated media are becoming common.</li>
              <li>People need tools to verify digital authenticity.</li>
              <li>Deepfakes can harm trust, identity, and safety.</li>
            </ul>
          </div>
        </div>
      </section>

      {/* Disclaimer */}
      <section className="max-w-3xl mx-auto text-center bg-orange-950/20 border border-orange-500/20 p-6 rounded-lg">
        <h3 className="font-semibold text-orange-400 mb-2">Disclaimer</h3>
        <p className="text-orange-200/80 text-sm">
          Praman AI provides AI-based predictions. Results may not always be 100% accurate and should not be treated as absolute or legal proof.
        </p>
      </section>
    </div>
  );
}
