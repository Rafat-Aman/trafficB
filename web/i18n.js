/* English / Bangla for the pages the public sees: the sign-in popup (authgate.js), the driver portal (portal.html, portal.js),
   the printable notice (notice.html) and the privacy notice (privacy.html). The staff dashboard stays in English.

   How it works
   - Every string is in DICT below as { en, bn }. Markup in the page names its string with data-i18n="key" (sets the
     text), data-i18n-html="key" (for the few strings that carry <b> or <br>), or data-i18n-attr="placeholder:key;
     aria-label:key2". Script-built text calls I18N.t("key", {vars}) (plain text) or I18N.html("key", {vars})
     (markup; the vars are escaped).
   - The language is the saved choice (localStorage "lang"), else Bangla when the browser's language starts with
     "bn", else English. <html lang> follows it. Any element with data-lang-switch gets an "English | বাংলা" switch.
   - Text that comes from the server (the AI's explanation, server messages, the notice's {{…}} values) is not
     translated: it stays in English, and the pages say so where it matters.

   Wording: মামলা = citation, জরিমানা = fine, নম্বর প্লেট = number plate, আপত্তি = dispute (used throughout,
   never আপিল), প্রমাণ = evidence, ঘটনা নং = case number. */
(() => {
  "use strict";

  // !! The Bangla below needs proofreading by a native speaker on the team before it is shown to the public. !!
  const DICT = {
    // ---- shared
    "lang.group": { en: "Language", bn: "ভাষা" },
    "s.signout": { en: "Sign out", bn: "সাইন আউট" },
    "s.signingout": { en: "Signing out…", bn: "সাইন আউট হচ্ছে…" },
    "s.signedinas": { en: "Signed in as ", bn: "সাইন ইন করেছেন: " },
    "s.outfail": { en: "Could not sign out: the server did not answer. Check your connection and try again.",
                   bn: "সাইন আউট করা যায়নি: সার্ভার থেকে সাড়া পাওয়া যায়নি। ইন্টারনেট সংযোগ দেখে আবার চেষ্টা করুন।" },
    "role.driver": { en: "Driver", bn: "চালক" },
    "role.admin": { en: "Administrator", bn: "প্রশাসক" },
    "role.controller": { en: "Traffic police", bn: "ট্রাফিক পুলিশ" },
    "err.offline": { en: "We could not reach the server. Check your internet connection and try again.",
                     bn: "সার্ভারের সঙ্গে যোগাযোগ করা যায়নি। ইন্টারনেট সংযোগ দেখে আবার চেষ্টা করুন।" },
    "err.server": { en: "Something went wrong on our side. Please try again in a few minutes.",
                    bn: "আমাদের দিকে একটি সমস্যা হয়েছে। কয়েক মিনিট পরে আবার চেষ্টা করুন।" },
    "err.generic": { en: "That did not work. Please reload the page and try again.",
                     bn: "কাজটি হয়নি। পাতাটি আবার লোড করে চেষ্টা করুন।" },
    "err.signedout": { en: "You have been signed out. Please sign in again.", bn: "আপনি সাইন আউট হয়ে গেছেন। আবার সাইন ইন করুন।" },
    "inEnglish": { en: "Shown in English", bn: "ইংরেজিতে দেখানো হচ্ছে" },
    "privacy": { en: "Privacy", bn: "গোপনীয়তা" },
    "kmh": { en: "km/h", bn: "কিমি/ঘণ্টা" },

    // ---- sign-in page
    // The sign-in popup and the signed-out states (web/authgate.js)
    "g.title": { en: "Sign in to continue", bn: "চালিয়ে যেতে সাইন ইন করুন" },
    "g.why": { en: "You need to be signed in to do this. Nothing has been sent yet.",
               bn: "এটি করতে সাইন ইন করতে হবে। এখনো কিছুই পাঠানো হয়নি।" },
    "g.expired": { en: "Your session has ended. Sign in again to carry on; what you were doing is kept.",
                   bn: "আপনার সেশন শেষ হয়ে গেছে। চালিয়ে যেতে আবার সাইন ইন করুন; আপনার কাজ যেমন ছিল তেমনই থাকবে।" },
    "g.cancel": { en: "Cancel", bn: "বাতিল" },
    "g.close": { en: "Close", bn: "বন্ধ করুন" },
    "g.prompt": { en: "Sign in to see this.", bn: "এটি দেখতে সাইন ইন করুন।" },
    "g.signin": { en: "Sign in", bn: "সাইন ইন" },
    "g.cancelled": { en: "Sign-in was cancelled, so nothing was done.", bn: "সাইন ইন বাতিল করা হয়েছে, তাই কিছুই করা হয়নি।" },
    "g.needsignin": { en: "Sign in to see this.", bn: "এটি দেখতে সাইন ইন করুন।" },
    "g.wrongdriver": { en: "You are signed in with a driver account. This page is for traffic police and staff; your own citations are on the driver portal.",
                       bn: "আপনি চালকের অ্যাকাউন্ট দিয়ে সাইন ইন করেছেন। এই পাতাটি ট্রাফিক পুলিশ ও কর্মীদের জন্য; আপনার মামলাগুলো চালক পোর্টালে আছে।" },
    "g.wrongstaff": { en: "You are signed in with a staff account. The driver portal is for drivers; your work is in the control room.",
                      bn: "আপনি কর্মীর অ্যাকাউন্ট দিয়ে সাইন ইন করেছেন। চালক পোর্টাল চালকদের জন্য; আপনার কাজ কন্ট্রোল রুমে।" },
    "g.openportal": { en: "Open my citations", bn: "আমার মামলা খুলুন" },
    "g.opendash": { en: "Open the control room", bn: "কন্ট্রোল রুম খুলুন" },
    "g.visitor": { en: "Visitor view", bn: "দর্শনার্থী" },
    "g.dash": { en: "Control room", bn: "কন্ট্রোল রুম" },
    "g.portal": { en: "Driver portal", bn: "চালক পোর্টাল" },
    "g.portalprompt": { en: "Sign in to see the citations issued to you or your vehicles.",
                        bn: "আপনার বা আপনার যানবাহনের নামে দেওয়া মামলা দেখতে সাইন ইন করুন।" },
    "l.title": { en: "Sign in · Dhaka Traffic Surveillance", bn: "সাইন ইন · ঢাকা ট্রাফিক নজরদারি" },
    "l.h1": { en: "Dhaka Traffic Surveillance", bn: "ঢাকা ট্রাফিক নজরদারি" },
    "l.sub": { en: "Sign in to continue.", bn: "চালিয়ে যেতে সাইন ইন করুন।" },
    "l.gnew": { en: "New here? Signing in with Google creates your driver account.",
                bn: "নতুন? Google দিয়ে সাইন ইন করলে আপনার চালক অ্যাকাউন্ট তৈরি হয়ে যাবে।" },
    "l.invite": { en: "This site is invite-only for now.", bn: "এই সাইটে আপাতত শুধু আমন্ত্রিতরাই প্রবেশ করতে পারেন।" },
    "l.or": { en: "or", bn: "অথবা" },
    "l.who": { en: "Who is signing in", bn: "কে সাইন ইন করছেন" },
    "l.tdriver": { en: "I am a driver", bn: "আমি চালক" },
    "l.tstaff": { en: "Traffic police / staff", bn: "ট্রাফিক পুলিশ / কর্মী" },
    "l.licence": { en: "Driving licence number", bn: "ড্রাইভিং লাইসেন্স নম্বর" },
    "l.licenceph": { en: "e.g. DK-1234567…", bn: "যেমন DK-1234567…" },
    "l.code": { en: "The 6-digit code sent to your mobile", bn: "আপনার মোবাইলে পাঠানো ৬ সংখ্যার কোড" },
    "l.sendcode": { en: "Send me a code", bn: "আমাকে কোড পাঠান" },
    "l.sending": { en: "Sending the code…", bn: "কোড পাঠানো হচ্ছে…" },
    "l.signin": { en: "Sign in", bn: "সাইন ইন" },
    "l.signingin": { en: "Signing in…", bn: "সাইন ইন হচ্ছে…" },
    "l.restart": { en: "Use a different licence number", bn: "অন্য লাইসেন্স নম্বর দিন" },
    "l.user": { en: "Username", bn: "ব্যবহারকারীর নাম" },
    "l.pass": { en: "Password", bn: "পাসওয়ার্ড" },
    "l.foot": { en: "Your licence number identifies you; the code is what signs you in.<br>We never ask for it by phone or message.",
                bn: "লাইসেন্স নম্বর দিয়ে আপনাকে শনাক্ত করা হয়; সাইন ইন হয় কোড দিয়ে।<br>আমরা কখনো ফোন বা মেসেজে এই কোড চাই না।" },
    "l.needlicence": { en: "Type your driving licence number first, e.g. DK-1234567.",
                       bn: "আগে আপনার ড্রাইভিং লাইসেন্স নম্বর লিখুন, যেমন DK-1234567।" },
    "l.needcode": { en: "Type the 6-digit code from the text message.", bn: "এসএমএসে পাওয়া ৬ সংখ্যার কোডটি লিখুন।" },
    "l.needboth": { en: "Type your username and password.", bn: "ব্যবহারকারীর নাম ও পাসওয়ার্ড লিখুন।" },
    "l.opening": { en: "Opening your citations…", bn: "আপনার মামলাগুলো খোলা হচ্ছে…" },
    "l.openingdash": { en: "Opening the dashboard…", bn: "ড্যাশবোর্ড খোলা হচ্ছে…" },
    "l.demo": { en: "Shown because this server is in demonstration mode. A hosted one sends it by SMS and never displays it.",
                bn: "এই সার্ভারটি প্রদর্শনী (ডেমো) মোডে চলছে, তাই কোডটি এখানে দেখানো হলো। আসল সার্ভার কোডটি এসএমএসে পাঠায়, কখনো পর্দায় দেখায় না।" },
    "l.fail": { en: "Sign-in did not work (error {n}). Please try again.", bn: "সাইন ইন হয়নি (ত্রুটি {n})। আবার চেষ্টা করুন।" },

    // ---- driver portal
    "p.title": { en: "My citations · Dhaka Traffic Surveillance", bn: "আমার মামলা · ঢাকা ট্রাফিক নজরদারি" },
    "p.h1": { en: "My citations", bn: "আমার মামলা" },
    "p.lead": { en: "Fines issued to you or to your vehicles. Open one to see the photos and the video, then pay it or dispute it.",
                bn: "আপনার বা আপনার যানবাহনের নামে দেওয়া জরিমানা। কোনো মামলা খুলে ছবি ও ভিডিও দেখুন, তারপর জরিমানা পরিশোধ করুন অথবা আপত্তি জানান।" },
    "p.loading": { en: "Loading…", bn: "লোড হচ্ছে…" },
    "p.citations": { en: "Citations", bn: "মামলা" },
    "p.count1": { en: "{n} citation", bn: "{n}টি মামলা" },
    "p.countN": { en: "{n} citations", bn: "{n}টি মামলা" },
    // The server's own note above the list, in Bangla (the English is the server's text, shown as it comes).
    "p.note": { en: "", bn: "এই তালিকায় আছে আপনার নামে নিবন্ধিত যানবাহনের বিরুদ্ধে দেওয়া মামলা। সিস্টেম যানবাহন চেনে নম্বর প্লেট দেখে, চালককে নয়; তাই মামলায় দেখা যায় কোন যানবাহন জড়িত ছিল, কে চালাচ্ছিলেন তা নয়।" },
    "p.none": { en: "You have no citations.", bn: "আপনার নামে কোনো মামলা নেই।" },
    "p.nonehelp": { en: "Nothing has been issued to you or to a vehicle on your account. If you own a vehicle, add its number plate below: once the traffic authority has checked that it is yours, any citation for it will show here.",
                    bn: "আপনার বা আপনার অ্যাকাউন্টের কোনো যানবাহনের নামে কিছু দেওয়া হয়নি। আপনার যানবাহন থাকলে নিচে এর নম্বর প্লেট যোগ করুন। ট্রাফিক কর্তৃপক্ষ যাচাই করার পর ওই যানবাহনের কোনো মামলা থাকলে এখানে দেখা যাবে।" },
    "p.vehicles": { en: "My vehicles", bn: "আমার যানবাহন" },
    "p.novehicles": { en: "No vehicles on your account yet.", bn: "আপনার অ্যাকাউন্টে এখনো কোনো যানবাহন নেই।" },
    "p.awaiting": { en: "awaiting verification", bn: "যাচাইয়ের অপেক্ষায়" },
    "p.addlabel": { en: "Add a vehicle you own (number plate)", bn: "আপনার যানবাহন যোগ করুন (নম্বর প্লেট)" },
    "p.addph": { en: "e.g. DHAKA METRO-GA 12-3456…", bn: "যেমন DHAKA METRO-GA 12-3456…" },
    "p.add": { en: "Add vehicle", bn: "যানবাহন যোগ করুন" },
    "p.adding": { en: "Adding…", bn: "যোগ করা হচ্ছে…" },
    "p.addneed": { en: "Type the number plate first, e.g. DHAKA METRO-GA 12-3456.", bn: "আগে নম্বর প্লেট লিখুন, যেমন DHAKA METRO-GA 12-3456।" },
    "p.added": { en: "Vehicle added. It shows as awaiting verification until the authority has checked it.",
                 bn: "যানবাহন যোগ হয়েছে। কর্তৃপক্ষ যাচাই না করা পর্যন্ত এটি “যাচাইয়ের অপেক্ষায়” দেখাবে।" },
    "p.addnote": { en: "A vehicle you add shows nothing until the traffic authority has checked that it is yours.",
                   bn: "যানবাহনটি আপনার কিনা, ট্রাফিক কর্তৃপক্ষ তা যাচাই না করা পর্যন্ত এর কোনো তথ্য দেখা যাবে না।" },
    "p.see": { en: "See the evidence →", bn: "প্রমাণ দেখুন →" },
    "p.secs": { en: "{n} s into the recording", bn: "রেকর্ডিংয়ের {n} সেকেন্ডে" },
    "p.citno": { en: "Citation {no}", bn: "মামলা নং {no}" },
    "p.b.withdrawn": { en: "withdrawn", bn: "প্রত্যাহার করা হয়েছে" },
    "p.b.review": { en: "dispute under review", bn: "আপত্তি পর্যালোচনাধীন" },
    "p.b.decided": { en: "dispute decided", bn: "আপত্তির সিদ্ধান্ত হয়েছে" },
    "p.st.unpaid": { en: "Unpaid", bn: "অপরিশোধিত" },
    "p.st.paid": { en: "Paid", bn: "পরিশোধিত" },
    "p.st.paused": { en: "Paused by dispute", bn: "আপত্তির কারণে স্থগিত" },
    "p.st.cancelled": { en: "Cancelled", bn: "বাতিল" },
    "p.notset": { en: "Amount not set by the authority", bn: "কর্তৃপক্ষ এখনো জরিমানার পরিমাণ ঠিক করেনি" },
    "p.money": { en: "BDT {n}", bn: "{n} টাকা" },
    "p.finetbd": { en: "set by the authority", bn: "কর্তৃপক্ষ নির্ধারণ করবে" },
    "p.payment": { en: "Payment", bn: "পরিশোধ" },
    "p.dueby": { en: "Due by {d}.", bn: "পরিশোধের শেষ তারিখ: {d}।" },
    "p.paidat": { en: "Paid {d}", bn: "পরিশোধ করা হয়েছে: {d}" },
    "p.testpaid": { en: "Test - no money moved", bn: "পরীক্ষামূলক – কোনো টাকা লেনদেন হয়নি" },
    "p.invoice": { en: "Download invoice (PDF)", bn: "রসিদ ডাউনলোড করুন (PDF)" },
    "p.paybtn": { en: "Pay the fine", bn: "জরিমানা পরিশোধ করুন" },
    "p.payloading": { en: "Loading payment details…", bn: "পরিশোধের তথ্য লোড হচ্ছে…" },
    "p.payfail": { en: "Payment details could not be loaded.", bn: "পরিশোধের তথ্য লোড করা যায়নি।" },
    "p.close": { en: "Close", bn: "বন্ধ করুন" },
    "p.ssl": { en: "Pay with SSLCommerz (card, bKash, Nagad, bank)", bn: "SSLCommerz দিয়ে পরিশোধ করুন (কার্ড, বিকাশ, নগদ, ব্যাংক)" },
    "p.sslleave": { en: "You will leave this site to pay on SSLCommerz.", bn: "পরিশোধের জন্য আপনাকে SSLCommerz-এর পাতায় নিয়ে যাওয়া হবে।" },
    "p.sandbox": { en: "Sandbox: not real money.", bn: "পরীক্ষামূলক: আসল টাকা নয়।" },
    "p.nocard": { en: "Your card details are never sent to us.", bn: "আপনার কার্ডের তথ্য কখনো আমাদের কাছে আসে না।" },
    "p.testnote": { en: "Test — no money moves", bn: "পরীক্ষামূলক — কোনো টাকা লেনদেন হবে না" },
    "p.simok": { en: "Simulate successful payment", bn: "সফল পরিশোধের পরীক্ষা" },
    "p.simno": { en: "Simulate declined payment", bn: "ব্যর্থ পরিশোধের পরীক্ষা" },
    "p.nopay": { en: "Online payment is not available right now. Please try again later, or contact the traffic authority quoting the citation number.",
                 bn: "এই মুহূর্তে অনলাইনে পরিশোধ করা যাচ্ছে না। পরে আবার চেষ্টা করুন, অথবা মামলা নম্বর উল্লেখ করে ট্রাফিক কর্তৃপক্ষের সঙ্গে যোগাযোগ করুন।" },
    "p.r.paid": { en: "Payment received. Your invoice is on the citation page.", bn: "পরিশোধ সম্পন্ন হয়েছে। রসিদ মামলার পাতায় পাবেন।" },
    "p.r.checking": { en: "Your payment is being confirmed. Refresh in a minute.", bn: "আপনার পরিশোধ যাচাই করা হচ্ছে। এক মিনিট পরে পাতাটি আবার লোড করুন।" },
    "p.r.cancelled": { en: "Payment cancelled. Nothing was charged.", bn: "পরিশোধ বাতিল হয়েছে। কোনো টাকা কাটা হয়নি।" },
    "p.r.failed": { en: "The payment was not completed, or could not be confirmed. If money left your account, quote the citation number to the authority.",
                    bn: "পরিশোধ সম্পন্ন হয়নি, অথবা নিশ্চিত করা যায়নি। আপনার অ্যাকাউন্ট থেকে টাকা কেটে থাকলে মামলা নম্বর উল্লেখ করে কর্তৃপক্ষকে জানান।" },
    "p.issued": { en: "Issued {d}.", bn: "দেওয়া হয়েছে: {d}।" },
    "p.fine": { en: "Fine: {f}.", bn: "জরিমানা: {f}।" },
    "p.voidnote": { en: "The authority has withdrawn this citation; it is void and no longer applies.",
                    bn: "কর্তৃপক্ষ এই মামলা প্রত্যাহার করেছে; এটি বাতিল, আর প্রযোজ্য নয়।" },
    "p.quote": { en: "Quote this number when you contact the traffic authority.", bn: "ট্রাফিক কর্তৃপক্ষের সঙ্গে যোগাযোগের সময় এই নম্বরটি উল্লেখ করুন।" },
    "p.what": { en: "What happened", bn: "কী ঘটেছিল" },
    "p.whatnote": { en: "This was written automatically from the photographs and the record. Look at the pictures and the video below: they are the evidence, this is only a description of them.",
                    bn: "এই বিবরণটি ছবি ও রেকর্ড থেকে স্বয়ংক্রিয়ভাবে লেখা। নিচের ছবি ও ভিডিও দেখুন: সেগুলোই প্রমাণ, এটি শুধু তার বিবরণ।" },
    "p.d.yours": { en: "Your dispute", bn: "আপনার আপত্তি" },
    "p.d.filed": { en: "Filed {d}", bn: "জমা দেওয়া হয়েছে: {d}" },
    "p.d.decision": { en: "Decision", bn: "সিদ্ধান্ত" },
    "p.d.waiting": { en: "A member of staff will review the evidence and your statement. You will see the decision here.",
                     bn: "একজন কর্মকর্তা প্রমাণ ও আপনার বক্তব্য পর্যালোচনা করবেন। সিদ্ধান্ত এখানেই দেখতে পাবেন।" },
    "p.d.stands": { en: "The citation stands. There is no further dispute in this system; contact the traffic authority if you wish to take it further.",
                    bn: "মামলাটি বহাল আছে। এই সিস্টেমে আর আপত্তি জানানোর সুযোগ নেই; আরও এগোতে চাইলে ট্রাফিক কর্তৃপক্ষের সঙ্গে যোগাযোগ করুন।" },
    "p.d.s.open": { en: "", bn: "পর্যালোচনাধীন" },
    "p.d.s.accepted": { en: "", bn: "গৃহীত: মামলা প্রত্যাহার করা হয়েছে" },
    "p.d.s.upheld": { en: "", bn: "গৃহীত হয়নি: মামলা বহাল" },
    "p.d.s.moot": { en: "", bn: "বন্ধ: মামলা প্রত্যাহার করা হয়েছে" },
    "p.d.title": { en: "Dispute this citation", bn: "এই মামলায় আপত্তি জানান" },
    "p.d.help": { en: "You can dispute it until <b>{until}</b> ({days} days from the day it was issued), once. Write what you believe is wrong, in plain text, 20 to 2000 characters. Look at the pictures and the video above first and say what they do or do not show. A member of staff decides; you cannot attach files in this version.",
                  bn: "মামলা দেওয়ার দিন থেকে {days} দিনের মধ্যে, অর্থাৎ <b>{until}</b> পর্যন্ত, আপনি একবার আপত্তি জানাতে পারবেন। কী ভুল হয়েছে বলে মনে করেন, তা সহজ ভাষায় ২০ থেকে ২০০০ অক্ষরের মধ্যে লিখুন। আগে ওপরের ছবি ও ভিডিও দেখুন, এবং সেগুলোতে কী দেখা যায় বা যায় না তা লিখুন। সিদ্ধান্ত নেবেন একজন কর্মকর্তা; এই সংস্করণে কোনো ফাইল যুক্ত করা যায় না।" },
    "p.d.label": { en: "Why you believe this citation is wrong", bn: "কেন মনে করেন মামলাটি ভুল" },
    "p.d.ph": { en: "Why do you believe this citation is wrong?…", bn: "কেন মনে করেন মামলাটি ভুল?…" },
    "p.d.count": { en: "{n} / 2000 characters", bn: "{n} / ২০০০ অক্ষর" },
    "p.d.min": { en: " (at least 20)", bn: " (কমপক্ষে ২০)" },
    "p.d.submit": { en: "Submit dispute", bn: "আপত্তি জমা দিন" },
    "p.d.sure": { en: "Send this dispute now?", bn: "আপত্তিটি এখন পাঠাবেন?" },
    "p.d.once": { en: "You can dispute a citation only once, and you cannot change it afterwards.",
                  bn: "একটি মামলায় একবারই আপত্তি জানানো যায়, পরে আর বদলানো যায় না।" },
    "p.d.yes": { en: "Yes, send my dispute", bn: "হ্যাঁ, আপত্তি পাঠান" },
    "p.d.no": { en: "Keep editing", bn: "আরও লিখব" },
    "p.d.sending": { en: "Sending…", bn: "পাঠানো হচ্ছে…" },
    "p.d.short": { en: "Please write a little more: at least 20 characters (you have {n}).",
                   bn: "আরেকটু লিখুন: কমপক্ষে ২০টি অক্ষর লাগবে (এখন আছে {n}টি)।" },
    "p.back": { en: "← Back to my citations", bn: "← আমার মামলায় ফিরে যান" },
    "p.case": { en: "Case {id}", bn: "ঘটনা নং {id}" },
    "p.ev.scene": { en: "The scene, with the vehicle outlined", bn: "ঘটনাস্থল, যানবাহনটি চিহ্নিত" },
    "p.ev.close": { en: "Close-up", bn: "কাছ থেকে তোলা ছবি" },
    "p.ev.plate": { en: "Number plate as read", bn: "যেভাবে নম্বর প্লেট পড়া হয়েছে" },
    "p.ev.clip": { en: "Video clip around the event", bn: "ঘটনার সময়ের ভিডিও ক্লিপ" },
    "p.ev.stopped": { en: "", bn: "যানবাহনটি যখন থেমে ছিল" },
    "p.ev.expire": { en: "The links to these pictures and the video stop working after an hour. If one stops opening, go back and open the case again.",
                     bn: "এই ছবি ও ভিডিওর লিংক এক ঘণ্টা পর আর কাজ করে না। কোনোটি না খুললে ফিরে গিয়ে মামলাটি আবার খুলুন।" },
    "p.rec": { en: "What the system recorded", bn: "সিস্টেম যা রেকর্ড করেছে" },
    "p.recnote": { en: "Written automatically from the images above. The images and the video are the evidence; this description is a summary of them.",
                   bn: "ওপরের ছবি থেকে স্বয়ংক্রিয়ভাবে লেখা। ছবি ও ভিডিওই প্রমাণ; এই বিবরণ শুধু সেগুলোর সারসংক্ষেপ।" },
    "p.foot": { en: "If you believe this is wrong, use the dispute form above. If the vehicle is not yours, contact the traffic authority quoting case {id}.",
                bn: "এটি ভুল মনে হলে ওপরের আপত্তি ফর্ম ব্যবহার করুন। যানবাহনটি আপনার না হলে ঘটনা নং {id} উল্লেখ করে ট্রাফিক কর্তৃপক্ষের সঙ্গে যোগাযোগ করুন।" },
    "p.opening": { en: "Opening the case…", bn: "মামলাটি খোলা হচ্ছে…" },
    "p.openfail": { en: "Could not open this case.", bn: "মামলাটি খোলা যায়নি।" },
    "p.loadfail": { en: "We could not load your citations.", bn: "আপনার মামলাগুলো লোড করা যায়নি।" },
    "p.retry": { en: "Try again", bn: "আবার চেষ্টা করুন" },
    "p.outfail": { en: "Could not sign out.", bn: "সাইন আউট করা যায়নি।" },

    // Violation names and vehicle classes for the portal. The server's English title is used for any code not here.
    "v.V1": { en: "", bn: "বাস স্টপের বাইরে বাস থামানো" },
    "v.V2": { en: "", bn: "গতিসীমা অতিক্রম" },
    "v.V3": { en: "", bn: "রাস্তার পাশে অবৈধ পার্কিং" },
    "v.V4": { en: "", bn: "উল্টো পথে গাড়ি চালানো" },
    "v.V5": { en: "", bn: "নিষিদ্ধ সাদা দাগ অতিক্রম" },
    "v.V6": { en: "", bn: "হেলমেট ছাড়া মোটরসাইকেল চালানো" },
    "v.V7": { en: "", bn: "চলাচলের লেন আটকে রাখা" },
    "v.V8": { en: "", bn: "নিষিদ্ধ সড়কে যানবাহন চালানো" },
    "v.V9": { en: "", bn: "বাস লেনে অন্য যানবাহন" },
    "v.V10": { en: "", bn: "বেপরোয়া বা অনিরাপদ চালনা" },
    "v.V11": { en: "", bn: "প্রায়-সংঘর্ষ বা সংঘর্ষ" },
    "c.Bus": { en: "", bn: "বাস" }, "c.Car": { en: "", bn: "প্রাইভেট কার" }, "c.CNG": { en: "", bn: "সিএনজি অটোরিকশা" },
    "c.Motorbike": { en: "", bn: "মোটরসাইকেল" }, "c.Truck": { en: "", bn: "ট্রাক" }, "c.Pickup": { en: "", bn: "পিকআপ" },
    "c.Leguna": { en: "", bn: "লেগুনা" }, "c.Easybike": { en: "", bn: "ইজিবাইক" }, "c.Rickshaw": { en: "", bn: "রিকশা" },
    "c.Van": { en: "", bn: "ভ্যান" }, "c.MPV": { en: "", bn: "মাইক্রোবাস" }, "c.Bicycle": { en: "", bn: "বাইসাইকেল" },
    "c.Bhotbhoti": { en: "", bn: "ভটভটি" }, "c.PowerTiller": { en: "", bn: "পাওয়ার টিলার" },

    // ---- printable notice (the {{…}} values in the page come from the server and stay in English)
    "n.back": { en: "← Back to the case", bn: "← ঘটনায় ফিরে যান" },
    "n.print": { en: "Print / Save as PDF", bn: "প্রিন্ট / PDF হিসেবে সংরক্ষণ" },
    "n.h1": { en: "Traffic Violation Notice", bn: "ট্রাফিক আইন লঙ্ঘনের নোটিশ" },
    "n.sub": { en: "Automated camera detection, verified by a reviewing officer", bn: "ক্যামেরায় স্বয়ংক্রিয়ভাবে শনাক্ত, পর্যালোচনাকারী কর্মকর্তা দ্বারা যাচাইকৃত" },
    "n.caseno": { en: "Case no.", bn: "ঘটনা নং" },
    "n.class": { en: "Vehicle class:", bn: "যানবাহনের ধরন:" },
    "n.vehno": { en: "Vehicle no. in the recording:", bn: "রেকর্ডিংয়ে যানবাহনের নম্বর:" },
    "n.citno": { en: "Citation no.", bn: "মামলা নং" },
    "n.issued": { en: "Issued", bn: "দেওয়া হয়েছে" },
    "n.fine": { en: "Fine", bn: "জরিমানা" },
    "n.seal": { en: "Evidence seal (SHA-256)", bn: "প্রমাণের সিল (SHA-256)" },
    "n.what": { en: "What happened, in plain English", bn: "কী ঘটেছিল" },
    "n.whatnote": { en: "This is also the explanation the driver sees with the citation.", bn: "চালক মামলার সঙ্গে এই ব্যাখ্যাটিই দেখেন।" },
    "n.plate": { en: "Number plate", bn: "নম্বর প্লেট" },
    "n.when": { en: "Date & time", bn: "তারিখ ও সময়" },
    "n.camera": { en: "Camera", bn: "ক্যামেরা" },
    "n.location": { en: "Location", bn: "স্থান" },
    "n.zone": { en: "Road zone", bn: "সড়কের অংশ" },
    "n.speed": { en: "Speed (for information only)", bn: "গতি (শুধু তথ্যের জন্য)" },
    "n.note": { en: "Officer note", bn: "কর্মকর্তার মন্তব্য" },
    "n.reported": { en: "Reported:", bn: "রিপোর্ট করা হয়েছে:" },
    "n.signoff": { en: "Reviewing officer (name, signature)", bn: "পর্যালোচনাকারী কর্মকর্তা (নাম, স্বাক্ষর)" },
    "n.date": { en: "Date", bn: "তারিখ" },
    "n.printed": { en: "Printed", bn: "প্রিন্ট করা হয়েছে:" },
    "n.foot": { en: "Speed is shown only as a descriptor of the scene and is never the basis of a citation. The evidence video clip is kept with case no.",
                bn: "গতি শুধু ঘটনার বর্ণনা হিসেবে দেখানো হয়েছে; এর ভিত্তিতে কখনো মামলা দেওয়া হয় না। প্রমাণের ভিডিও ক্লিপটি সংরক্ষিত আছে এই ঘটনা নম্বরের সঙ্গে:" },
    "n.alt.crop": { en: "Close-up of the vehicle", bn: "যানবাহনের কাছ থেকে তোলা ছবি" },
    "n.alt.plate": { en: "Number plate", bn: "নম্বর প্লেট" },
    "n.alt.scene": { en: "Scene at the time of the violation", bn: "আইন লঙ্ঘনের সময়ের দৃশ্য" },
    "n.values": { en: "", bn: "এই নোটিশের তথ্যগুলো (মান) ইংরেজিতে দেখানো হচ্ছে।" },

    // ---- privacy notice
    "pv.title": { en: "Privacy · Dhaka Traffic Surveillance", bn: "গোপনীয়তা · ঢাকা ট্রাফিক নজরদারি" },
    "pv.h1": { en: "Privacy notice", bn: "গোপনীয়তা নীতি" },
    "pv.updated": { en: "Dhaka Traffic Surveillance · trafficbd.me · last updated 9 November 2026",
                    bn: "ঢাকা ট্রাফিক নজরদারি · trafficbd.me · সর্বশেষ হালনাগাদ: ৯ নভেম্বর ২০২৬" },
    "pv.intro": { en: "This site is a final-year student project (NSU CSE499, Group 05) that demonstrates automatic detection of traffic violations in Dhaka. It is a demonstration, not a government service: citations shown here have no legal effect, and payments use a test gateway.",
                  bn: "এই সাইটটি একটি স্নাতক পর্যায়ের শিক্ষার্থী প্রকল্প (NSU CSE499, Group 05), যা ঢাকায় স্বয়ংক্রিয়ভাবে ট্রাফিক আইন লঙ্ঘন শনাক্ত করা দেখায়। এটি একটি প্রদর্শনী, কোনো সরকারি সেবা নয়: এখানে দেখানো মামলার কোনো আইনি কার্যকারিতা নেই, এবং পরিশোধ হয় একটি পরীক্ষামূলক গেটওয়েতে।" },
    "pv.h.google": { en: "If you sign in with Google", bn: "আপনি Google দিয়ে সাইন ইন করলে" },
    "pv.google": { en: "We receive, and keep, only three things from Google: your name, your email address, and Google's account identifier for you. We use them to sign you in and to show you cases recorded against vehicles linked to your account. We never see your Google password, and we do not ask Google for access to your mail, contacts, files or anything else.",
                   bn: "Google থেকে আমরা শুধু তিনটি তথ্য পাই ও রাখি: আপনার নাম, ইমেইল ঠিকানা এবং আপনার Google অ্যাকাউন্টের শনাক্তকারী। এগুলো দিয়ে আপনাকে সাইন ইন করানো হয় এবং আপনার অ্যাকাউন্টের সঙ্গে যুক্ত যানবাহনের বিরুদ্ধে রেকর্ড হওয়া ঘটনা দেখানো হয়। আপনার Google পাসওয়ার্ড আমরা কখনো দেখি না, এবং আপনার মেইল, পরিচিতি, ফাইল বা অন্য কিছুতে প্রবেশের অনুমতি Google-এর কাছে চাই না।" },
    "pv.h.else": { en: "What else we store", bn: "আমরা আর কী সংরক্ষণ করি" },
    "pv.else1": { en: "Number plates you add to your account, and whether the traffic authority has verified them.",
                  bn: "আপনার অ্যাকাউন্টে যোগ করা নম্বর প্লেট, এবং ট্রাফিক কর্তৃপক্ষ সেগুলো যাচাই করেছে কিনা।" },
    "pv.else2": { en: "When you signed in, and from which network address, kept in an audit log so misuse can be traced.",
                  bn: "কখন এবং কোন নেটওয়ার্ক ঠিকানা থেকে সাইন ইন করেছেন; অপব্যবহার খুঁজে বের করতে এটি একটি নিরীক্ষা লগে রাখা হয়।" },
    "pv.else3": { en: "Camera footage and evidence pictures of recorded violations. Footage on this demonstration site comes from recorded test videos.",
                  bn: "রেকর্ড হওয়া আইন লঙ্ঘনের ক্যামেরা ফুটেজ ও প্রমাণের ছবি। এই প্রদর্শনী সাইটের ফুটেজ আগে ধারণ করা পরীক্ষামূলক ভিডিও থেকে নেওয়া।" },
    "pv.h.who": { en: "Who can see it", bn: "কারা এটি দেখতে পারেন" },
    "pv.who": { en: "Only you, and the site's traffic-police and administrator accounts. We do not sell or share your information, show advertising, or use it for anything other than running this site.",
                bn: "শুধু আপনি, এবং সাইটের ট্রাফিক পুলিশ ও প্রশাসক অ্যাকাউন্ট। আমরা আপনার তথ্য বিক্রি বা কারও সঙ্গে শেয়ার করি না, বিজ্ঞাপন দেখাই না, এবং এই সাইট চালানো ছাড়া অন্য কোনো কাজে ব্যবহার করি না।" },
    "pv.h.long": { en: "How long we keep it", bn: "কত দিন রাখা হয়" },
    "pv.long": { en: "Until the project ends or you ask us to delete your account, whichever comes first.",
                 bn: "প্রকল্প শেষ হওয়া পর্যন্ত, অথবা আপনি অ্যাকাউন্ট মুছে ফেলতে বলা পর্যন্ত, যেটি আগে ঘটে।" },
    "pv.h.delete": { en: "Deleting your account", bn: "অ্যাকাউন্ট মুছে ফেলা" },
    "pv.del1": { en: "Contact", bn: "অ্যাকাউন্ট মুছে ফেলতে, যে ইমেইল ঠিকানা দিয়ে সাইন ইন করেছেন সেখান থেকে" },
    "pv.del2": { en: "from the email address you signed in with, and we will delete your account and the plates linked to it. You can also remove this site's access at any time from your Google account's security settings (Third-party apps & services).",
                 bn: "-এর সঙ্গে যোগাযোগ করুন; আমরা আপনার অ্যাকাউন্ট ও এর সঙ্গে যুক্ত নম্বর প্লেট মুছে দেব। আপনি যেকোনো সময় আপনার Google অ্যাকাউন্টের নিরাপত্তা সেটিংস (Third-party apps & services) থেকেও এই সাইটের প্রবেশাধিকার সরিয়ে দিতে পারেন।" },
    "pv.team": { en: "the project team", bn: "প্রকল্প দল" },
    "pv.back": { en: "Back to sign in", bn: "সাইন ইন পাতায় ফিরে যান" },
  };

  const KEY = "lang";
  function initial() {
    try { const s = localStorage.getItem(KEY); if (s === "en" || s === "bn") return s; } catch (e) { /* storage blocked */ }
    const nav = (navigator.languages && navigator.languages[0]) || navigator.language || "";
    return /^bn\b/i.test(nav) ? "bn" : "en";
  }
  let lang = initial();
  document.documentElement.lang = lang;
  const listeners = [];

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const fill = (s, vars, enc) => (vars ? s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? enc(vars[k]) : m)) : s);
  // The string for the current language. A Bangla entry left empty falls back to the English; an English entry left
  // empty means "the page shows the server's own English here" (use has() first).
  const raw = (key) => { const e = DICT[key]; if (!e) return key; return lang === "bn" ? (e.bn || e.en || "") : (e.en || ""); };
  const t = (key, vars) => fill(raw(key), vars, (x) => String(x));
  const html = (key, vars) => fill(raw(key), vars, esc);
  const has = (key) => !!(DICT[key] && DICT[key][lang]);
  // Numbers in the page's language (Bangla digits in Bangla). Identifiers such as case numbers are never passed here.
  const num = (n, opts) => { try { return new Intl.NumberFormat(lang === "bn" ? "bn-BD" : "en-US", opts).format(n); } catch (e) { return String(n); } };

  function apply(root) {
    const r = root || document;
    document.documentElement.lang = lang;
    r.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
    r.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = raw(el.dataset.i18nHtml); });
    r.querySelectorAll("[data-i18n-attr]").forEach((el) => {
      el.dataset.i18nAttr.split(";").forEach((pair) => {
        const [attr, key] = pair.split(":").map((x) => x.trim());
        if (attr && key) el.setAttribute(attr, t(key));
      });
    });
    const titleKey = document.documentElement.dataset.i18nTitle;
    if (titleKey) document.title = t(titleKey);
    document.querySelectorAll("[data-lang-switch] button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
    document.querySelectorAll("[data-lang-switch] [role=group]").forEach((g) => g.setAttribute("aria-label", "Language / ভাষা"));
  }

  function set(next) {
    if (next !== "en" && next !== "bn" || next === lang) return;
    lang = next;
    try { localStorage.setItem(KEY, lang); } catch (e) { /* storage blocked: the choice lasts for this page only */ }
    apply();
    listeners.forEach((fn) => { try { fn(lang); } catch (e) { /* one page's redraw must not stop another's */ } });
  }

  // "English | বাংলা": each name is written in its own language, so it can be found whichever is showing.
  function mountSwitches() {
    document.querySelectorAll("[data-lang-switch]").forEach((box) => {
      if (box.dataset.mounted) return;
      box.dataset.mounted = "1";
      box.classList.add("lang-switch");
      box.innerHTML = `<span role="group" aria-label="Language / ভাষা"><button type="button" data-lang="en" lang="en">English</button><span aria-hidden="true">|</span><button type="button" data-lang="bn" lang="bn">বাংলা</button></span>`;
      box.addEventListener("click", (e) => { const b = e.target.closest("button[data-lang]"); if (b) set(b.dataset.lang); });
    });
  }

  function start() { mountSwitches(); apply(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();

  window.I18N = { t, html, has, num, apply, set, lang: () => lang, onChange: (fn) => listeners.push(fn) };
})();
