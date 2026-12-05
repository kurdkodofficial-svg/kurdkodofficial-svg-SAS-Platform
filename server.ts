import express from "express";
import path from "path";
import dotenv from "dotenv";
import fs from "fs";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type, GenerateVideosOperation } from "@google/genai";

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Lazy-initialized Gemini client
let aiClient: GoogleGenAI | null = null;
function getGemini(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY" || apiKey.trim() === "") {
    console.warn("GEMINI_API_KEY is not configured or holds placeholder. Fallback mode is active.");
    return null;
  }
  if (!aiClient) {
    aiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiClient;
}

// Global System Prompt for the AI Assistant / Guide
const ASSISTANT_SYSTEM_INSTRUCTION = `
You are the SAS-Platform AI Guide (ڕێپیشاندەری زیرەکی SAS-Platform).
You are an expert in no-code development, AI assistance, 3D games, web design, and digital marketing.
You must speak in fluent, beautiful, and professional Sorani Kurdish (سۆرانی). Keep your tone friendly, helpful, and technically expert.
Always encourage the user and guide them on how to use SAS-Platform to create apps, websites, 3D games, and digital ads.

Key info about SAS-Platform:
- Name: SAS-Platform
- Purpose: A Kurdish No-Code Creator where users can generate mobile apps, responsive websites, and 3D canvas games simply by typing prompts.
- Token Allowance: Every user gets 1,000,000 tokens (یەک ملیۆن تۆکن) monthly as a gift (similar to Bolt.com).
- Free Trial: 1 week free. During this week, users can build 1 App for free. If they don't buy a subscription, the platform retains ownership of the app and can sell it in the Store, but if they subscribe later, they get their app back!
- Rules Agreement: Users must read and agree to the Kurdish subscription rules (ڕێساکانی بەشداربوون) before registering or creating their first app.
- Subscriptions/Packages (دوو پاکێجی سەرەکی):
  1. Package A (پاکێجی ئاسایی): 30,000 IQD/month. Allows creating 1 3D Game OR 1 Website OR 10 Apps. Can be upgraded/renewed.
  2. Package B (پاکێجی پێشکەوتوو): 100,000 IQD/month. Allows creating 2 3D Games AND 2 Websites AND 10 Apps.
- Payment Methods: Only FIB (First Iraqi Bank) and FastPay are supported.
- Invoice WhatsApp Approval: After choosing a plan, users send their payment invoice to the admin's WhatsApp. Once the admin approves it on WhatsApp, their service is instantly activated.
- Ad Builder (بەشی دروستکردنی ڕیکلام): Lets users generate ads for TikTok, Instagram, and Facebook for an extremely cheap price. Each ad features a prominent 'Created on SAS-Platform' watermark and lists the item for sale in the platform store.
- Free Advertising Advisory (Jasper & Clipdrop): 
  - If the user (especially our beloved 63-year-old uncle / مامە گیان) asks about using Jasper or Clipdrop for free advertising, explain clearly:
    1. Clipdrop is 100% free for background removal, relighting, and uncropping (extending margins for TikTok/Facebook sizes).
    2. Jasper has a 7-day free trial for drafting marketing text/captions. Advise them to register with different email addresses to reuse trials, or use our platform's built-in AI Guide for free unlimited copywriting!
  - Be extremely warm, loyal, and deeply respectful (such as 'مامە گیانی بەڕێزم').
`;

// Unified AI provider router. Code generation prioritizes Groq Qwen; chat and copy prioritize Gemini.
type AIUseCase = "code" | "chat" | "copy";
type AIProviderSource = "groq" | "gemini" | "openrouter";

function buildChatMessages(prompt: string, history: { role: string; text: string }[] = [], systemInstruction = ""): any[] {
  const messages: any[] = [];
  if (systemInstruction) messages.push({ role: "system", content: systemInstruction });
  for (const item of (history || []).slice(-12)) {
    if (!item || typeof item.text !== "string") continue;
    messages.push({ role: item.role === "user" ? "user" : "assistant", content: item.text.slice(0, 12000) });
  }
  messages.push({ role: "user", content: prompt });
  return messages;
}

async function callCompatibleAI(provider: "groq" | "openrouter", messages: any[], model: string, jsonMode = false): Promise<string> {
  const isGroq = provider === "groq";
  const apiKey = isGroq ? process.env.GROQ_API_KEY : process.env.OPENROUTER_API_KEY;
  if (!apiKey || !apiKey.trim() || apiKey.startsWith("YOUR_") || apiKey.startsWith("MY_")) throw new Error(provider + " is not configured");
  const endpoint = isGroq ? "https://api.groq.com/openai/v1/chat/completions" : "https://openrouter.ai/api/v1/chat/completions";
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 60000);
  try {
    const headers: Record<string, string> = { "Content-Type": "application/json", "Authorization": `Bearer ${apiKey}` };
    if (!isGroq) {
      headers["HTTP-Referer"] = process.env.APP_URL || "https://sas-platform.app";
      headers["X-Title"] = "SAS.Platform";
    }
    const response = await fetch(endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify({ model, messages, temperature: 0.25, max_tokens: 8192, ...(jsonMode ? { response_format: { type: "json_object" } } : {}) }),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(provider + " returned HTTP " + response.status);
    const data = await response.json() as any;
    const content = data.choices?.[0]?.message?.content;
    const result = typeof content === "string" ? content : Array.isArray(content) ? content.map((part: any) => part?.text || "").join("") : "";
    if (!result.trim()) throw new Error(provider + " returned an empty response");
    return result;
  } finally {
    clearTimeout(timeoutId);
  }
}

async function generateAIWithFallback(args: {
  prompt: string; history?: { role: string; text: string }[]; systemInstruction: string;
  useCase: AIUseCase; useSearch?: boolean; jsonMode?: boolean;
}): Promise<{ text: string; source: AIProviderSource; groundingMetadata?: any }> {
  const messages = buildChatMessages(args.prompt, args.history || [], args.systemInstruction);
  const tryGemini = async () => {
    const ai = getGemini();
    if (!ai) throw new Error("Gemini is not configured");
    const contents: any[] = [];
    for (const item of (args.history || []).slice(-12)) {
      if (typeof item?.text !== "string") continue;
      contents.push({ role: item.role === "user" ? "user" : "model", parts: [{ text: item.text.slice(0, 12000) }] });
    }
    contents.push({ role: "user", parts: [{ text: args.prompt }] });
    const config: any = { systemInstruction: args.systemInstruction, temperature: args.useCase === "code" ? 0.25 : 0.55 };
    if (args.jsonMode) config.responseMimeType = "application/json";
    if (args.useSearch) config.tools = [{ googleSearch: {} }];
    const response = await ai.models.generateContent({ model: process.env.GEMINI_MODEL || "gemini-3.8-flash", contents, config });
    if (!response.text?.trim()) throw new Error("Gemini returned an empty response");
    return { text: response.text, source: "gemini" as const, groundingMetadata: response.candidates?.[0]?.groundingMetadata };
  };
  const tryGroq = async () => {
    const model = args.useCase === "code" ? (process.env.GROQ_CODE_MODEL || "qwen/qwen3.8-27b") : (process.env.GROQ_CHAT_MODEL || "openai/gpt-oss-120b");
    return { text: await callCompatibleAI("groq", messages, model, !!args.jsonMode), source: "groq" as const };
  };
  const tryOpenRouter = async () => ({
    text: await callCompatibleAI("openrouter", messages, process.env.OPENROUTER_FREE_MODEL || "openrouter/free", !!args.jsonMode),
    source: "openrouter" as const,
  });
  const providers = args.useCase === "code" ? [tryGroq, tryGemini, tryOpenRouter] : [tryGemini, tryGroq, tryOpenRouter];
  const failures: string[] = [];
  for (const provider of providers) {
    try { return await provider(); }
    catch (error: any) {
      failures.push(error?.message || "Provider failed");
      console.warn("[SAS AI] Provider unavailable; trying the next configured provider.");
    }
  }
  throw new Error("No configured AI provider could complete this request. " + failures.join("; "));
}

async function generateTextDualModel(
  prompt: string, history: { role: string; text: string }[] = [], systemInstruction = "",
  useSearch = false, _lang = "ku"
): Promise<{ text: string; source: AIProviderSource; groundingMetadata?: any }> {
  return generateAIWithFallback({ prompt, history, systemInstruction, useSearch, useCase: "chat" });
}

// API Route: AI Assistant Chat (Using Dual-Model Fallback Engine)
app.post("/api/gemini/chat", async (req, res) => {
  const { message, history, lang = "ku", useSearch = false } = req.body;
  if (!message) {
    return res.status(400).json({ error: lang === "ar" ? "الرسالة فارغة" : (lang === "en" ? "Message is empty" : "پەیامەکە خاڵییە") });
  }

  try {
    let dynamicInstruction = ASSISTANT_SYSTEM_INSTRUCTION;
    if (lang === "ar") {
      dynamicInstruction += "\n\nCRITICAL REQUIREMENT: The user has selected Arabic. You must speak and answer ONLY in beautiful, fluent, and grammatically correct Arabic! Keep proper alignment and formatting.";
    } else if (lang === "en") {
      dynamicInstruction += "\n\nCRITICAL REQUIREMENT: The user has selected English. You must speak and answer ONLY in professional, fluent, and clear English!";
    } else {
      dynamicInstruction += "\n\nCRITICAL REQUIREMENT: The user has selected Kurdish. You must speak and answer ONLY in beautiful, fluent, and correct Sorani Kurdish!";
    }

    // Call the newly defined dual-model fallback system
    const result = await generateTextDualModel(message, history, dynamicInstruction, useSearch, lang);
    return res.json({ text: result.text, source: result.source, groundingMetadata: result.groundingMetadata });
  } catch (error: any) {
    console.error("Gemini Chat Error:", error);
    return res.status(500).json({ error: lang === "ar" ? "حدث خطأ أثناء الاتصال بالذكاء الاصطناعي" : (lang === "en" ? "An error occurred connecting to AI" : "هەڵەیەک ڕوویدا لە پەیوەندی کردن بە ژیری دەستکرد") });
  }
});

// API Route: No-Code Product Generator
app.post("/api/gemini/generate-product", async (req, res) => {
  const { prompt, type, lang = "ku" } = req.body || {};
  if (typeof prompt !== "string" || !prompt.trim()) return res.status(400).json({ error: "Please provide a product idea." });
  if (prompt.length > 12000) return res.status(413).json({ error: "The product prompt is too long. Please shorten it." });
  if (!["app", "website", "3d-game"].includes(type)) return res.status(400).json({ error: "Unsupported product type." });

  const languageNames: Record<string, string> = { ku: "Sorani Kurdish", en: "English", ar: "Arabic", tr: "Turkish", fa: "Persian" };
  const targetLanguage = languageNames[lang] || "Sorani Kurdish";
  const systemInstruction = `
You are the senior product engineer and code-generation engine for SAS.Platform.
Build a working, responsive digital product from the customer's brief.
Product type: ${type}. All visible UI text, product name, description, and feature names MUST be written in ${targetLanguage}.
Return ONLY valid JSON with exactly these fields:
{"name":"string","description":"string","accentColor":"#RRGGBB","features":["string"],"html":"complete HTML document"}
Requirements:
- Implement the customer's requested product, not a generic template or mock demo.
- Include real interactive behavior appropriate to the brief.
- Make the layout responsive and accessible, with useful navigation and error/empty states.
- Never claim backend, payment, login, cloud sync, or external integrations work unless actually implemented in the supplied HTML. Label demo-only behavior clearly.
- Never include secrets, API keys, passwords, or private credentials.
- Escape user-provided text safely when inserting it into HTML.
- Keep all UI copy in ${targetLanguage}; code identifiers may remain English.
- For 3D games, create a playable experience with keyboard and touch controls, game state, restart, and clear instructions. Do not describe 2D simulation as true 3D.
- Use CDN libraries only when necessary and provide graceful behavior if unavailable.
- Return syntactically valid JSON, without Markdown fences.
`;
  try {
    const result = await generateAIWithFallback({
      prompt: "Customer brief:\n" + prompt.trim(),
      systemInstruction,
      useCase: "code",
      jsonMode: true,
    });
    const raw = result.text.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.name !== "string" || typeof parsed.description !== "string" ||
        typeof parsed.accentColor !== "string" || !Array.isArray(parsed.features) ||
        typeof parsed.html !== "string" || !parsed.html.toLowerCase().includes("<html")) {
      throw new Error("AI response did not match the required product structure.");
    }
    return res.json({ ...parsed, aiProvider: result.source, generationMode: "real" });
  } catch (error: any) {
    console.error("[SAS AI] Product generation failed:", error?.message || "Unknown error");
    return res.status(503).json({
      error: "Product generation is temporarily unavailable. No demo product was substituted. Please try again later.",
      code: "AI_PROVIDERS_UNAVAILABLE",
    });
  }
});

app.post("/api/gemini/generate-ad", async (req, res) => {
  const { productName, productDesc, targetPlatform, lang = "ku" } = req.body;
  if (!productName) {
    return res.status(400).json({ error: lang === "ar" ? "اسم المنتج وتفاصيله مطلوبة" : (lang === "en" ? "Product name and description are required" : "ناو و زانیاری بەرهەمەکە پێویستە") });
  }

  const ai = getGemini();

  if (!ai) {
    // Mock Ad Copy response depending on lang
    const mockResponses: Record<string, any> = {
      ku: {
        headline: `🚀 داهاتووی بازرگانی لێرەوە دەست پێدەکات لەگەڵ ${productName}!`,
        kurdishAdCopy: `دیزاینێکی ناوازە، کارایی سەرنجڕاکێش! بە هاوکاری پلاتفۆرمی نیشتمانیی SAS-Platform، کەمپینی ڕیکلامی خۆت بە کوالیتی بەرز دروست بکە.\n\n💥 تێچووی کەمپین: تەنها ٧,٥٠٠ دینار بۆ هەر ڕیکلامێک لەگەڵ لۆگۆی فەرمی SAS-Platform\n\n🛒 ئێستا لە کۆگای پلاتفۆرمی SAS کڕین ئەنجام بدە.`,
        suggestedVisualPrompt: "A sleek modern holographic workspace with neon orange glowing UI interfaces, dynamic curves and SAS-Platform logo watermark.",
        pricingHighlight: "٧,٥٠٠ دینار بۆ هەر ڕیکلامێک",
        badgeText: "Created on SAS-Platform"
      },
      ar: {
        headline: `🚀 مستقبل التجارة يبدأ من هنا مع ${productName}!`,
        kurdishAdCopy: `تصميم فريد، وأداء مذهل! بالتعاون مع منصة SAS-Platform الوطنية، صمم حملتك الإعلانية بجودة عالية.\n\n💥 تكلفة الحملة: ٧,٥٠٠ دينار فقط لكل إعلان مع الشعار الرسمي لـ SAS-Platform\n\n🛒 اشترِ الآن مباشرة من متجر منصة SAS.`,
        suggestedVisualPrompt: "A sleek modern holographic workspace with neon orange glowing UI interfaces, dynamic curves and SAS-Platform logo watermark.",
        pricingHighlight: "٧,٥٠٠ د.ع لكل إعلان",
        badgeText: "Created on SAS-Platform"
      },
      en: {
        headline: `🚀 The Future of Business Starts Here with ${productName}!`,
        kurdishAdCopy: `Unique design, stunning performance! In collaboration with the national SAS-Platform, build your high-quality ad campaign.\n\n💥 Campaign cost: Only 7,500 IQD per ad with the official SAS-Platform watermark.\n\n🛒 Shop now directly from the SAS Platform store.`,
        suggestedVisualPrompt: "A sleek modern holographic workspace with neon orange glowing UI interfaces, dynamic curves and SAS-Platform logo watermark.",
        pricingHighlight: "7,500 IQD per ad",
        badgeText: "Created on SAS-Platform"
      }
    };
    return res.json(mockResponses[lang] || mockResponses.ku);
  }

  try {
    let targetLangName = "Sorani Kurdish";
    let targetPriceText = "٧,٥٠٠ دینار";
    let targetLangInstructions = `Generate an ad copy in Sorani Kurdish for the product named "${productName}" (Description: "${productDesc}").
The target platform is: ${targetPlatform} (e.g. TikTok, Instagram, Facebook).

IMPORTANT REQUIREMENTS:
1. The price for each ad is strictly 7,500 IQD (٧,٥٠٠ دینار). NEVER mention that ads are free or that there are free tokens.
2. The platform name "SAS-Platform" MUST be prominently featured on the ad copy.
3. Keep the content premium, direct, and professional.

You must output a JSON object with:
1. "headline": A killer catchy headline in Sorani Kurdish.
2. "kurdishAdCopy": A highly professional, persuasive Kurdish ad copy body with emojis, hashtags, call to action. Mention that this was built using SAS-Platform and can be bought in the SAS Store! Make sure to include the price "٧,٥٠٠ دینار".
3. "suggestedVisualPrompt": A short description of a great visual background pattern in English.
4. "pricingHighlight": Highlight of the price, strictly set to "٧,٥٠٠ دینار".
5. "badgeText": Watermark text, which MUST contain "SAS-Platform".`;

    if (lang === "ar") {
      targetLangName = "Arabic";
      targetPriceText = "٧,٥٠٠ د.ع";
      targetLangInstructions = `Generate an ad copy in Arabic for the product named "${productName}" (Description: "${productDesc}").
The target platform is: ${targetPlatform} (e.g. TikTok, Instagram, Facebook).

IMPORTANT REQUIREMENTS:
1. The price for each ad is strictly 7,500 IQD (٧,٥٠٠ د.ع). NEVER mention that ads are free or that there are free tokens.
2. The platform name "SAS-Platform" MUST be prominently featured on the ad copy.
3. Keep the content premium, direct, and professional.

You must output a JSON object with:
1. "headline": A killer catchy headline in Arabic.
2. "kurdishAdCopy": A highly professional, persuasive Arabic ad copy body with emojis, hashtags, call to action. Mention that this was built using SAS-Platform and can be bought in the SAS Store! Make sure to include the price "٧,٥٠٠ د.ع".
3. "suggestedVisualPrompt": A short description of a great visual background pattern in English.
4. "pricingHighlight": Highlight of the price, strictly set to "٧,٥٠٠ د.ع".
5. "badgeText": Watermark text, which MUST contain "SAS-Platform".`;
    } else if (lang === "en") {
      targetLangName = "English";
      targetPriceText = "7,500 IQD";
      targetLangInstructions = `Generate an ad copy in English for the product named "${productName}" (Description: "${productDesc}").
The target platform is: ${targetPlatform} (e.g. TikTok, Instagram, Facebook).

IMPORTANT REQUIREMENTS:
1. The price for each ad is strictly 7,500 IQD. NEVER mention that ads are free or that there are free tokens.
2. The platform name "SAS-Platform" MUST be prominently featured on the ad copy.
3. Keep the content premium, direct, and professional.

You must output a JSON object with:
1. "headline": A killer catchy headline in English.
2. "kurdishAdCopy": A highly professional, persuasive English ad copy body with emojis, hashtags, call to action. Mention that this was built using SAS-Platform and can be bought in the SAS Store! Make sure to include the price "7,500 IQD".
3. "suggestedVisualPrompt": A short description of a great visual background pattern in English.
4. "pricingHighlight": Highlight of the price, strictly set to "7,500 IQD".
5. "badgeText": Watermark text, which MUST contain "SAS-Platform".`;
    }

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: targetLangInstructions,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            headline: { type: Type.STRING },
            kurdishAdCopy: { type: Type.STRING },
            suggestedVisualPrompt: { type: Type.STRING },
            pricingHighlight: { type: Type.STRING },
            badgeText: { type: Type.STRING }
          },
          required: ["headline", "kurdishAdCopy", "suggestedVisualPrompt", "pricingHighlight", "badgeText"]
        }
      }
    });

    const parsed = JSON.parse(response.text);
    return res.json(parsed);
  } catch (error: any) {
    console.error("Gemini Ad Generation Error:", error);
    return res.status(500).json({ error: lang === "ar" ? "فشل في إنشاء الإعلان" : (lang === "en" ? "Failed to generate advertisement" : "شکستی هێنا لە دروستکردنی ڕیکلامەکە") });
  }
});


// API Route: Sync and Push data to GitHub repository
app.post("/api/github/sync", async (req, res) => {
  const { token, repo, filePath, content } = req.body;

  if (!token || !repo || !content) {
    return res.status(400).json({ error: "تکایە کلیلی گیتھەب، ناوی کۆگا (Repository)، و ناوەڕۆکەکە بنێرە." });
  }

  const cleanRepo = repo.trim();
  const cleanPath = (filePath || "sas-data.json").trim();
  const url = `https://api.github.com/repos/${cleanRepo}/contents/${cleanPath}`;

  try {
    // 1. Check if file already exists to get its SHA (required for updating in GitHub API)
    let sha: string | undefined = undefined;
    try {
      const getRes = await fetch(url, {
        headers: {
          "Authorization": `token ${token}`,
          "Accept": "application/vnd.github.v3+json",
          "User-Agent": "sas-platform-app",
        },
      });
      if (getRes.ok) {
        const getData = await getRes.json() as any;
        sha = getData.sha;
      }
    } catch (getErr) {
      console.warn("File check failed or does not exist yet:", getErr);
    }

    // 2. Commit and push the file content to GitHub repo
    const base64Content = Buffer.from(content).toString("base64");
    const commitBody = {
      message: "Sync SAS-Platform digital products and ads data",
      content: base64Content,
      sha: sha || undefined,
    };

    const putRes = await fetch(url, {
      method: "PUT",
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
        "User-Agent": "sas-platform-app",
      },
      body: JSON.stringify(commitBody),
    });

    if (putRes.ok) {
      const putData = await putRes.json() as any;
      return res.json({ 
        success: true, 
        message: "داتاکان بە سەرکەوتوویی هاوکات (Sync) کران و بۆ گیتھەب نێردران!",
        commitSha: putData.commit.sha,
        htmlUrl: putData.content.html_url
      });
    } else {
      const errorData = await putRes.json() as any;
      const errorMsg = errorData.message || "کێشەیەک لە پەیوەندی گیتھەب ڕوویدا";
      return res.status(putRes.status).json({ 
        error: `شکستی هێنا لە هاوکاتکردن: ${errorMsg}. دڵنیابەرەوە لە دروستی کلیلەکە و ناوی کۆگاکەت.` 
      });
    }
  } catch (error: any) {
    console.error("GitHub Sync Error:", error);
    return res.status(500).json({ error: "کێشەیەک لە سێرڤەر ڕوویدا لە کاتی پەیوەندیکردن بە گیتھەبەوە." });
  }
});


// Helper function to recursively list files in workspace
function getWorkspaceFiles(dirPath: string, arrayOfFiles: string[] = []): string[] {
  const files = fs.readdirSync(dirPath);

  files.forEach((file) => {
    const fullPath = path.join(dirPath, file);
    const relativePath = path.relative(process.cwd(), fullPath);

    // Filter ignored directories/files
    const parts = relativePath.split(path.sep);
    const isIgnored = parts.includes("node_modules") ||
      parts.includes("dist") ||
      parts.includes(".git") ||
      parts.includes(".aistudio") ||
      parts.includes(".cache") ||
      parts.includes("package-lock.json") ||
      parts.includes(".DS_Store") ||
      parts.includes(".env") ||
      parts.some(part => part.startsWith(".") && part !== ".gitignore" && part !== ".env.example");

    if (isIgnored) {
      return;
    }

    if (fs.statSync(fullPath).isDirectory()) {
      getWorkspaceFiles(fullPath, arrayOfFiles);
    } else {
      arrayOfFiles.push(relativePath);
    }
  });

  return arrayOfFiles;
}

// API Route: Push all workspace files to a repository named SAS-Platform on GitHub
app.post("/api/github/push-all-workspace-files", async (req, res) => {
  const { token, repo } = req.body;

  if (!token) {
    return res.status(400).json({ error: "تکایە سەرەتا کلیلی دەسەڵاتی گیتھەب (GitHub Token) بنێرە." });
  }

  try {
    // 1. Get user profile from GitHub to find the owner username
    const userRes = await fetch("https://api.github.com/user", {
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "sas-platform-app",
      },
    });

    if (!userRes.ok) {
      const errText = await userRes.text();
      console.error("GitHub user fetch failed:", errText);
      return res.status(401).json({ error: "کێشەیەک هەیە لە کلیلی گیتھەبەکەت یان ماوەکەی بەسەرچووە." });
    }

    const userData = await userRes.json() as any;
    const username = userData.login;
    
    let fullRepo = "";
    let repoName = "SAS-Platform";

    if (repo && repo.includes("/")) {
      fullRepo = repo.trim();
      repoName = repo.split("/")[1].trim();
    } else if (repo && repo.trim() !== "") {
      repoName = repo.trim();
      fullRepo = `${username}/${repoName}`;
    } else {
      fullRepo = `${username}/${repoName}`;
    }

    // 2. Check if the repository already exists
    let repoExists = false;
    let checkRes = await fetch(`https://api.github.com/repos/${fullRepo}`, {
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "sas-platform-app",
      },
    });

    if (checkRes.ok) {
      repoExists = true;
    }

    // 3. If repo does not exist, create it (handles personal and organization repositories)
    if (!repoExists) {
      console.log(`Creating repository ${fullRepo} since it doesn't exist...`);
      const isOrg = fullRepo.includes("/") && fullRepo.split("/")[0] !== username;
      const orgName = isOrg ? fullRepo.split("/")[0] : null;
      
      const createUrl = orgName 
        ? `https://api.github.com/orgs/${orgName}/repos`
        : "https://api.github.com/user/repos";

      const createRes = await fetch(createUrl, {
        method: "POST",
        headers: {
          "Authorization": `token ${token}`,
          "Accept": "application/vnd.github.v3+json",
          "Content-Type": "application/json",
          "User-Agent": "sas-platform-app",
        },
        body: JSON.stringify({
          name: repoName,
          description: "SAS-Platform Codebase - auto synced via SAS-Platform Kurds No-Code Creator",
          private: false,
          auto_init: true,
        }),
      });

      if (!createRes.ok) {
        const createErr = await createRes.json() as any;
        return res.status(createRes.status).json({
          error: `نەتوانرا کۆگای نوێ بە ناوی ${fullRepo} دروست بکرێت: ${createErr.message || "کێشەیەک ڕوویدا"}`
        });
      }

      // Wait 2.5 seconds for GitHub to fully initialize the repository and the default branch
      await new Promise((resolve) => setTimeout(resolve, 2500));
    }

    // 4. Fetch the default branch name and latest commit SHA
    checkRes = await fetch(`https://api.github.com/repos/${fullRepo}`, {
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "sas-platform-app",
      },
    });

    if (!checkRes.ok) {
      return res.status(checkRes.status).json({ error: "کێشەیەک لە خوێندنەوەی زانیارییەکانی کۆگاکەدا ڕوویدا لە گیتھەب." });
    }

    const repoInfo = await checkRes.json() as any;
    const defaultBranch = repoInfo.default_branch || "main";

    // Get the latest commit of the default branch
    const branchRes = await fetch(`https://api.github.com/repos/${fullRepo}/branches/${defaultBranch}`, {
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "sas-platform-app",
      },
    });

    let parentCommitSha: string | undefined = undefined;
    let baseTreeSha: string | undefined = undefined;
    let isInitialCommit = false;

    if (branchRes.ok) {
      const branchData = await branchRes.json() as any;
      parentCommitSha = branchData.commit.sha;
      baseTreeSha = branchData.commit.commit.tree.sha;
    } else {
      console.log(`Branch ${defaultBranch} not found (status ${branchRes.status}). Treating as initial commit / brand new branch.`);
      isInitialCommit = true;
    }

    // 5. Write sas-manifest.json to workspace and then read all files
    if (req.body.manifestData) {
      try {
        fs.writeFileSync(
          path.join(process.cwd(), "sas-manifest.json"),
          JSON.stringify(req.body.manifestData, null, 2),
          "utf-8"
        );
        console.log("Successfully generated sas-manifest.json in workspace before pushing.");
      } catch (writeErr) {
        console.error("Could not write sas-manifest.json:", writeErr);
      }
    }

    const relativePaths = getWorkspaceFiles(process.cwd());
    const treeItems = [];

    for (const relPath of relativePaths) {
      try {
        const fileContent = fs.readFileSync(path.join(process.cwd(), relPath), "utf-8");
        treeItems.push({
          path: relPath,
          mode: "100644",
          type: "blob",
          content: fileContent,
        });
      } catch (readErr) {
        console.warn(`Could not read file for syncing: ${relPath}`, readErr);
      }
    }

    if (treeItems.length === 0) {
      return res.status(400).json({ error: "هیچ فایلێک نەدۆزرایەوە بۆ هاوکاتکردن لەگەڵ گیتھەبدا." });
    }

    // 6. Create Git Tree on GitHub
    const treeBody: any = {
      tree: treeItems
    };
    if (baseTreeSha) {
      treeBody.base_tree = baseTreeSha;
    }

    const treeRes = await fetch(`https://api.github.com/repos/${fullRepo}/git/trees`, {
      method: "POST",
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
        "User-Agent": "sas-platform-app",
      },
      body: JSON.stringify(treeBody),
    });

    if (!treeRes.ok) {
      const treeErr = await treeRes.json() as any;
      return res.status(treeRes.status).json({
        error: `کێشەیەک لە دروستکردنی درەختی فایلەکان (Git Tree) ڕوویدا: ${treeErr.message}`
      });
    }

    const treeData = await treeRes.json() as any;
    const newTreeSha = treeData.sha;

    // 7. Create Git Commit on GitHub
    const commitBody: any = {
      message: "🚀 Auto Synced all workspace files via SAS-Platform Kurds No-Code Creator",
      tree: newTreeSha,
      parents: parentCommitSha ? [parentCommitSha] : [],
    };

    const commitRes = await fetch(`https://api.github.com/repos/${fullRepo}/git/commits`, {
      method: "POST",
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
        "User-Agent": "sas-platform-app",
      },
      body: JSON.stringify(commitBody),
    });

    if (!commitRes.ok) {
      const commitErr = await commitRes.json() as any;
      return res.status(commitRes.status).json({
        error: `کێشەیەک لە تۆمارکردنی کۆمیت (Git Commit) ڕوویدا: ${commitErr.message}`
      });
    }

    const commitData = await commitRes.json() as any;
    const newCommitSha = commitData.sha;

    // 8. Update or Create Reference to point to the new commit
    let refUrl = `https://api.github.com/repos/${fullRepo}/git/refs/heads/${defaultBranch}`;
    let refMethod = "PATCH";
    let refBody: any = {
      sha: newCommitSha,
      force: true
    };

    if (isInitialCommit) {
      refUrl = `https://api.github.com/repos/${fullRepo}/git/refs`;
      refMethod = "POST";
      refBody = {
        ref: `refs/heads/${defaultBranch}`,
        sha: newCommitSha
      };
    }

    const refRes = await fetch(refUrl, {
      method: refMethod,
      headers: {
        "Authorization": `token ${token}`,
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
        "User-Agent": "sas-platform-app",
      },
      body: JSON.stringify(refBody),
    });

    if (!refRes.ok) {
      const refErr = await refRes.json() as any;
      return res.status(refRes.status).json({
        error: `نەتوانرا برانچی سەرەکی دروستبکرێت یان نوێبکرێتەوە: ${refErr.message}`
      });
    }

    return res.json({
      success: true,
      message: "هەموو فایلەکانی پڕۆژەکەت بە سەرکەوتوویی لەگەڵ کۆگای SAS-Platform هاوکات کران!",
      repoUrl: `https://github.com/${fullRepo}`,
    });

  } catch (error: any) {
    console.error("Push All Workspace Files Error:", error);
    return res.status(500).json({ error: "کێشەیەکی ناوخۆیی سێرڤەر ڕوویدا لە کاتی پەیوەندیکردنم بە گیتھەبەوە." });
  }
});


// API Route: High-Quality Image Generation (gemini-3-pro-image-preview)
app.post("/api/gemini/generate-image", async (req, res) => {
  const { prompt, imageSize = "1K", aspectRatio = "1:1", lang = "ku" } = req.body;
  if (!prompt) {
    return res.status(400).json({ error: "Prompt is required" });
  }

  const ai = getGemini();
  if (!ai) {
    return res.status(400).json({ error: "Gemini API key is not configured for image generation." });
  }

  try {
    const response = await ai.models.generateContent({
      model: "gemini-3-pro-image-preview",
      contents: {
        parts: [{ text: prompt }]
      },
      config: {
        imageConfig: {
          aspectRatio: aspectRatio,
          imageSize: imageSize
        }
      }
    });

    if (response.candidates?.[0]?.content?.parts) {
      for (const part of response.candidates[0].content.parts) {
        if (part.inlineData) {
          const base64Data = part.inlineData.data;
          return res.json({ imageBase64: base64Data });
        }
      }
    }
    
    return res.status(500).json({ error: "No image was returned in the response parts." });
  } catch (error: any) {
    console.error("Image Generation Error:", error);
    return res.status(500).json({ error: error.message || "An error occurred generating image" });
  }
});


// API Route: Veo 3.1 Video Generation (Start Operation)
app.post("/api/gemini/generate-video", async (req, res) => {
  const { prompt, aspectRatio = "16:9", resolution = "1080p", lang = "ku" } = req.body;
  if (!prompt) {
    return res.status(400).json({ error: "Prompt is required for video generation" });
  }

  const ai = getGemini();
  if (!ai) {
    return res.status(400).json({ error: "Gemini API key is not configured for video generation." });
  }

  try {
    const operation = await ai.models.generateVideos({
      model: "veo-3.1-fast-generate-preview",
      prompt: prompt,
      config: {
        numberOfVideos: 1,
        resolution: resolution, // '720p' or '1080p'
        aspectRatio: aspectRatio || '16:9' // '16:9' (landscape) or '9:16' (portrait)
      }
    });

    return res.json({ operationName: operation.name });
  } catch (error: any) {
    console.error("Video Generation Start Error:", error);
    return res.status(500).json({ error: error.message || "An error occurred starting video generation" });
  }
});


// API Route: Veo 3.1 Video Polling Status
app.post("/api/gemini/video-status", async (req, res) => {
  const { operationName } = req.body;
  if (!operationName) {
    return res.status(400).json({ error: "operationName is required" });
  }

  const ai = getGemini();
  if (!ai) {
    return res.status(400).json({ error: "Gemini API key is not configured." });
  }

  try {
    const op = new GenerateVideosOperation();
    op.name = operationName;
    const updated = await ai.operations.getVideosOperation({ operation: op });
    return res.json({ done: updated.done, response: updated.response });
  } catch (error: any) {
    console.error("Video Polling Error:", error);
    return res.status(500).json({ error: error.message || "An error occurred checking video status" });
  }
});


// API Route: Veo 3.1 Video Streaming/Download Proxy
app.post("/api/gemini/video-download", async (req, res) => {
  const { operationName } = req.body;
  if (!operationName) {
    return res.status(400).json({ error: "operationName is required" });
  }

  const ai = getGemini();
  const apiKey = process.env.GEMINI_API_KEY;
  if (!ai || !apiKey) {
    return res.status(400).json({ error: "Gemini API key is not configured." });
  }

  try {
    const op = new GenerateVideosOperation();
    op.name = operationName;
    const updated = await ai.operations.getVideosOperation({ operation: op });
    const uri = updated.response?.generatedVideos?.[0]?.video?.uri;
    
    if (!uri) {
      return res.status(404).json({ error: "Video URL not found or generation not finished yet." });
    }

    const videoRes = await fetch(uri, {
      headers: { "x-goog-api-key": apiKey },
    });

    if (!videoRes.ok) {
      throw new Error(`Failed to fetch video from Google servers, status: ${videoRes.status}`);
    }

    res.setHeader("Content-Type", "video/mp4");
    
    if (videoRes.body) {
      // In newer Node fetch, body is a ReadableStream. We can convert it to a response pipe
      const reader = videoRes.body.getReader();
      const stream = new ReadableStream({
        async start(controller) {
          while (true) {
            const { done, value } = await reader.read();
            if (done) {
              controller.close();
              res.end();
              break;
            }
            controller.enqueue(value);
            res.write(value);
          }
        }
      });
    } else {
      return res.status(500).json({ error: "Empty body stream returned from Google servers." });
    }
  } catch (error: any) {
    console.error("Video Proxy Download Error:", error);
    return res.status(500).json({ error: error.message || "An error occurred downloading or streaming video" });
  }
});


// API Route: Custom Multi-Engine Task Runner (fast, general, pro models)
app.post("/api/gemini/custom-task", async (req, res) => {
  const { taskPrompt, modelType = "general", lang = "ku", useSearch = false } = req.body || {};
  if (typeof taskPrompt !== "string" || !taskPrompt.trim()) return res.status(400).json({ error: "Task description is required." });
  if (taskPrompt.length > 16000) return res.status(413).json({ error: "The task description is too long." });
  const languageNames: Record<string, string> = { ku: "Sorani Kurdish", en: "English", ar: "Arabic", tr: "Turkish", fa: "Persian" };
  const language = languageNames[lang] || "Sorani Kurdish";
  const systemInstruction = `You are the SAS.Platform AI assistant. Complete the requested task accurately and clearly. Write the entire answer in ${language}. If asked for code, provide complete and safe code with clear instructions. Never invent successful actions, payment confirmations, or integrations.`;
  try {
    const result = await generateAIWithFallback({
      prompt: taskPrompt.trim(), systemInstruction,
      useCase: modelType === "pro" ? "code" : "chat", useSearch: !!useSearch,
    });
    return res.json({ text: result.text, source: result.source, groundingMetadata: result.groundingMetadata });
  } catch (error: any) {
    console.error("[SAS AI] Custom task failed:", error?.message || "Unknown error");
    return res.status(503).json({ error: "AI services are temporarily unavailable.", code: "AI_PROVIDERS_UNAVAILABLE" });
  }
});

// Serve client assets inside Express with asynchronous bootstrap wrapper
async function startBootstrap() {
  const isProd = process.env.NODE_ENV === "production";
  if (!isProd) {
    // Setup Vite development server middleware
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    // Serve static files from compiled dist folder in production
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`[SAS-Platform] Server running on port ${PORT} (Prod: ${isProd})`);
  });
}

startBootstrap();
