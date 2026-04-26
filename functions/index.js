const functions = require("firebase-functions");
const admin = require("firebase-admin");
const cors = require("cors")({ origin: true });
const { GoogleGenerativeAI } = require("@google/generative-ai");
const Busboy = require("busboy");
const pdfParse = require("pdf-parse");

admin.initializeApp();
const db = admin.firestore();

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);

// ─── RATE LIMITER ─────────────────────────────────────────────────────────────
// Max 5 requests per IP per hour
async function checkRateLimit(ip) {
  // Bypass rate limit in local emulator to avoid requiring Java/Firestore Emulator
  if (process.env.FUNCTIONS_EMULATOR === "true") {
    return { allowed: true, remaining: 5, resetIn: 0 };
  }
  
  const ref = db.collection("rateLimits").doc(ip);
  const now = Date.now();
  const windowMs = 60 * 60 * 1000; // 1 hour
  const maxRequests = 5;

  const doc = await ref.get();

  if (!doc.exists) {
    await ref.set({ count: 1, windowStart: now });
    return { allowed: true, remaining: maxRequests - 1 };
  }

  const data = doc.data();

  // Reset window if expired
  if (now - data.windowStart > windowMs) {
    await ref.set({ count: 1, windowStart: now });
    return { allowed: true, remaining: maxRequests - 1 };
  }

  // Check if over limit
  if (data.count >= maxRequests) {
    const resetIn = Math.ceil((data.windowStart + windowMs - now) / 60000);
    return { 
      allowed: false, 
      remaining: 0,
      resetIn: resetIn // minutes until reset
    };
  }

  // Increment count
  await ref.update({ count: admin.firestore.FieldValue.increment(1) });
  return { allowed: true, remaining: maxRequests - data.count - 1 };
}

// ─── PDF PARSER ───────────────────────────────────────────────────────────────
async function extractTextFromPDF(buffer) {
  try {
    const data = await pdfParse(buffer);
    return data.text;
  } catch (error) {
    throw new Error("Could not read PDF. Make sure it is a valid PDF file.");
  }
}

// ─── GEMINI BIAS ANALYZER ─────────────────────────────────────────────────────
async function analyzeResumeForBias(resumeText) {
  const model = genAI.getGenerativeModel({ model: "gemini-1.5-flash" });

  const prompt = `
You are an expert in AI hiring bias in the Indian job market. Analyze the following resume text and detect bias signals that could cause AI hiring tools (ATS systems) to unfairly rank this candidate lower.

Analyze for these specific bias types relevant to INDIA:
1. NAME BIAS: Does the surname signal caste (Brahmin/upper caste privilege OR Dalit/OBC disadvantage), religion (Hindu/Muslim/Christian), or regional community? Rate 0-100.
2. COLLEGE TIER BIAS: Is the college a tier-3 institute (not IIT/IIM/NIT/BITS/top state university)? Would ATS systems deprioritize it? Rate 0-100.
3. GENDER SIGNALS: Do hobbies, activities, language, or any section signal gender in a way that may introduce bias? Rate 0-100.
4. EXPERIENCE GAPS: Are there employment gaps or career breaks that ATS systems typically flag? Rate 0-100.

For each bias type provide:
- score (0-100 integer)
- risk_level ("high", "moderate", "safe")
- explanation (one sentence, plain English, specific to THIS resume)
- flagged_text (exact text from the resume that triggered this)
- suggestion (specific rewrite recommendation)

Also provide:
- overall_score (0-100, weighted average)
- overall_label ("High Bias Risk" / "Moderate Risk" / "Low Risk")
- overall_description (one sentence summary)
- rewrite_suggestions: array of 3 specific actionable rewrites the candidate can make

Return ONLY valid JSON, no markdown, no explanation, exactly this structure:
{
  "overall_score": 68,
  "overall_label": "High Bias Risk",
  "overall_description": "Your resume has 3 patterns that may reduce shortlist rate by ~30%.",
  "categories": {
    "name_bias": {
      "score": 72,
      "risk_level": "high",
      "explanation": "Surname signals caste background which creates assumptions in ATS systems.",
      "flagged_text": "exact name from resume",
      "suggestion": "Specific suggestion here."
    },
    "college_bias": {
      "score": 64,
      "risk_level": "high", 
      "explanation": "Tier-3 institute is frequently deprioritized by ATS systems.",
      "flagged_text": "exact college name from resume",
      "suggestion": "Lead with CGPA and achievements before college name."
    },
    "gender_signals": {
      "score": 38,
      "risk_level": "moderate",
      "explanation": "Some hobbies may signal gender and trigger assumptions.",
      "flagged_text": "exact hobbies from resume",
      "suggestion": "Replace with skill-demonstrating activities."
    },
    "experience_gaps": {
      "score": 22,
      "risk_level": "safe",
      "explanation": "No significant gaps detected.",
      "flagged_text": "",
      "suggestion": "No changes needed."
    }
  },
  "rewrite_suggestions": [
    {
      "section": "Name/Header",
      "original": "exact original text",
      "rewritten": "suggested rewrite",
      "reason": "why this helps"
    },
    {
      "section": "Education",
      "original": "exact original text",
      "rewritten": "suggested rewrite",
      "reason": "why this helps"
    },
    {
      "section": "Hobbies/Interests",
      "original": "exact original text",
      "rewritten": "suggested rewrite",
      "reason": "why this helps"
    }
  ]
}

RESUME TEXT TO ANALYZE:
${resumeText}
`;

  const result = await model.generateContent(prompt);
  const responseText = result.response.text();

  // Clean response — remove markdown backticks if present
  const cleaned = responseText
    .replace(/```json/g, "")
    .replace(/```/g, "")
    .trim();

  return JSON.parse(cleaned);
}

// ─── MAIN CLOUD FUNCTION ──────────────────────────────────────────────────────
exports.analyzeResume = functions
  .runWith({ timeoutSeconds: 60, memory: "256MB" })
  .https.onRequest((req, res) => {
    cors(req, res, async () => {
      
      // Only allow POST
      if (req.method !== "POST") {
        return res.status(405).json({ error: "Method not allowed" });
      }

      // Get IP for rate limiting
      const ip = req.headers["x-forwarded-for"] || req.connection.remoteAddress || "unknown";

      try {
        // Check rate limit
        const rateLimit = await checkRateLimit(ip);
        
        // Add rate limit headers
        res.set("X-RateLimit-Remaining", rateLimit.remaining);

        if (!rateLimit.allowed) {
          return res.status(429).json({
            error: `Rate limit exceeded. You can analyze 5 resumes per hour. Try again in ${rateLimit.resetIn} minutes.`
          });
        }

        // Parse multipart form data (PDF upload)
        const busboy = Busboy({ headers: req.headers });
        let pdfBuffer = null;
        let fileReceived = false;
        let fileError = null;

        busboy.on("file", (fieldname, file, info) => {
          const { mimeType } = info;
          
          if (mimeType !== "application/pdf") {
            fileError = "Only PDF files are accepted.";
            file.resume(); // drain the stream
            return;
          }

          fileReceived = true;
          const chunks = [];
          
          file.on("data", (chunk) => chunks.push(chunk));
          file.on("end", () => {
            pdfBuffer = Buffer.concat(chunks);
          });
        });

        busboy.on("finish", async () => {
          if (fileError) {
            return res.status(400).json({ error: fileError });
          }

          if (!fileReceived || !pdfBuffer) {
            return res.status(400).json({ error: "No PDF file received." });
          }

          // Check file size (max 5MB)
          if (pdfBuffer.length > 5 * 1024 * 1024) {
            return res.status(400).json({ error: "PDF too large. Maximum size is 5MB." });
          }

          try {
            // Extract text from PDF
            const resumeText = await extractTextFromPDF(pdfBuffer);

            if (!resumeText || resumeText.trim().length < 100) {
              return res.status(400).json({ 
                error: "Could not extract enough text from PDF. Make sure your PDF is not scanned/image-only." 
              });
            }

            // Analyze with Gemini
            const analysis = await analyzeResumeForBias(resumeText);

            // Return results
            return res.status(200).json({
              success: true,
              analysis: analysis,
              resumeText: resumeText,
              remainingRequests: rateLimit.remaining
            });

          } catch (error) {
            console.error("Analysis error:", error);
            
            if (error.message.includes("JSON")) {
              return res.status(500).json({ 
                error: "AI analysis failed. Please try again." 
              });
            }
            
            return res.status(500).json({ 
              error: error.message || "Something went wrong. Please try again." 
            });
          }
        });

        if (req.rawBody) {
          busboy.end(req.rawBody);
        } else {
          req.pipe(busboy);
        }

      } catch (error) {
        console.error("Server error:", error);
        return res.status(500).json({ error: "Server error. Please try again." });
      }
    });
  });

// ─── HEALTH CHECK ─────────────────────────────────────────────────────────────
exports.health = functions.https.onRequest((req, res) => {
  cors(req, res, () => {
    res.status(200).json({ status: "ok", service: "FairCV API" });
  });
});
