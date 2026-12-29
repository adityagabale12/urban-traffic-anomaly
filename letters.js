// The complaint letter, in the three languages a Pune office will read.

const at = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const LAW = { wrong_way: 184, weaving: 184, speeding: 183, stalled: 122 };

const EN = {
  who: { car: 'a car', motorcycle: 'a two-wheeler', bicycle: 'a bicycle', bus: 'a bus', truck: 'a truck', person: 'a person on foot' },
  say: {
    wrong_way: (w, f, d) => `${w} drove against the traffic for ${d} seconds at about ${f.speed} km/h`,
    stalled: (w, f, d) => `${w} stood on the road for ${d} seconds${f.overtaken ? ', and others had to go around it' : ''}`,
    speeding: (w, f) => `${w} passed at about ${f.speed} km/h${f.limit ? `, where the limit is ${f.limit} km/h` : ', far faster than the rest'}`,
    hard_brake: (w, f) => `${w} had to brake suddenly, from ${f.from} to ${f.to} km/h`,
    weaving: (w) => `${w} drove in a zigzag between other vehicles`,
    near_miss: (w, f, d, o) => `${w} and ${o} came within ${f.ttc} seconds of a collision`,
    person_on_road: (w, f, d, o) => `a person on foot was in the vehicle lane with ${o} about ${f.ttc} seconds away`,
    unusual: (w) => `${w} moved in an unusual and possibly dangerous way`,
  },
  ask: {
    wrong_way: 'close the gap in the divider that is used for wrong-side driving, or provide a proper U-turn nearby',
    stalled: 'keep this stretch clear of stopped vehicles and mark it as no-parking',
    speeding: 'add speed-calming such as a raised crossing, rumble strips or a speed camera',
    hard_brake: 'inspect the road here for potholes, unmarked speed breakers or hidden turns',
    weaving: 'arrange patrolling at this time of day',
    near_miss: 'provide a signal, a marked crossing or a clearer view at this spot',
    person_on_road: 'clear and repair the footpath so that people do not have to walk on the road',
  },
  law: (n) => ` (Motor Vehicles Act 1988, Section ${n})`,
  write: (x) => `To,
The Officer in Charge
${x.office || 'Traffic Police'}

Subject: Dangerous traffic at ${x.place}

Respected Sir or Madam,

I am writing about ${x.place}. A ${x.secs}-second video of this road${x.date ? `, filmed on ${x.date},` : ''} was checked with a computer program that follows every vehicle. In that short time it recorded:

${x.items}
${x.extra}
I request you to:

${x.asks}

I can share the video and photographs. Speeds are estimates from video and not from a certified speed gun.

Yours faithfully,
${x.name || '________________'}
${x.phone || ''}`,
  over: (a, b, l) => `Of ${b} vehicles measured, ${a} were above the limit of ${l} km/h.`,
  wait: (s, m) => `A person crossing on foot has to wait about ${s} seconds for a safe gap, and up to ${m} seconds.`,
};

const HI = {
  who: { car: 'एक कार', motorcycle: 'एक दोपहिया वाहन', bicycle: 'एक साइकिल', bus: 'एक बस', truck: 'एक ट्रक', person: 'एक पैदल व्यक्ति' },
  say: {
    wrong_way: (w, f, d) => `${w} ${d} सेकंड तक उल्टी दिशा में, लगभग ${f.speed} किमी/घंटा की गति से चला`.replace('कार ', 'कार ').replace(/(कार|साइकिल|बस)(.*)चला$/, '$1$2चली'),
    stalled: (w, f, d) => `${w} ${d} सेकंड तक सड़क पर खड़ा रहा${f.overtaken ? ' और दूसरों को घूमकर जाना पड़ा' : ''}`.replace(/(कार|साइकिल|बस)(.*)खड़ा रहा/, '$1$2खड़ी रही'),
    speeding: (w, f) => `${w} लगभग ${f.speed} किमी/घंटा की गति से निकला${f.limit ? `, जबकि सीमा ${f.limit} किमी/घंटा है` : ', जो बाकी वाहनों से बहुत अधिक है'}`.replace(/(कार|साइकिल|बस)(.*)निकला/, '$1$2निकली'),
    hard_brake: (w, f) => `${w} को अचानक ब्रेक लगाना पड़ा, गति ${f.from} से ${f.to} किमी/घंटा हो गई`,
    weaving: (w) => `${w} अन्य वाहनों के बीच टेढ़ा-मेढ़ा चला`.replace(/(कार|साइकिल|बस)(.*)चला$/, '$1$2चली'),
    near_miss: (w, f, d, o) => `${w} और ${o} के बीच टक्कर होते-होते बची (केवल ${f.ttc} सेकंड का अंतर)`,
    person_on_road: (w, f, d, o) => `एक पैदल व्यक्ति वाहनों की लेन में था और ${o} उससे लगभग ${f.ttc} सेकंड दूर था`.replace(/(कार|साइकिल|बस) उससे(.*)था$/, '$1 उससे$2थी'),
    unusual: (w) => `${w} असामान्य और संभवतः खतरनाक तरीके से चला`.replace(/(कार|साइकिल|बस)(.*)चला$/, '$1$2चली'),
  },
  ask: {
    wrong_way: 'डिवाइडर का वह कट बंद करें जिससे लोग उल्टी दिशा में जाते हैं, या पास में सही यू-टर्न दें',
    stalled: 'इस हिस्से को खड़े वाहनों से मुक्त रखें और नो-पार्किंग घोषित करें',
    speeding: 'गति कम करने के उपाय करें, जैसे ऊँचा क्रॉसिंग, रंबल स्ट्रिप या स्पीड कैमरा',
    hard_brake: 'यहाँ गड्ढों, बिना निशान वाले स्पीड ब्रेकर या छिपे मोड़ की जाँच करें',
    weaving: 'इस समय गश्त की व्यवस्था करें',
    near_miss: 'इस जगह सिग्नल या ज़ेब्रा क्रॉसिंग की व्यवस्था करें',
    person_on_road: 'फुटपाथ साफ़ और ठीक कराएँ ताकि लोगों को सड़क पर न चलना पड़े',
  },
  law: (n) => ` (मोटर वाहन अधिनियम 1988, धारा ${n})`,
  write: (x) => `सेवा में,
प्रभारी अधिकारी
${x.office || 'यातायात पुलिस'}

विषय: ${x.place} पर खतरनाक यातायात

महोदय/महोदया,

मैं ${x.place} के बारे में लिख रहा/रही हूँ। इस सड़क के ${x.secs} सेकंड के वीडियो${x.date ? ` (दिनांक ${x.date})` : ''} की जाँच एक कंप्यूटर प्रोग्राम से की गई, जो हर वाहन पर नज़र रखता है। इतने कम समय में यह दर्ज हुआ:

${x.items}
${x.extra}
आपसे निवेदन है कि:

${x.asks}

वीडियो और तस्वीरें मेरे पास उपलब्ध हैं। गति वीडियो से लगाया गया अनुमान है, प्रमाणित स्पीड गन से नहीं।

भवदीय,
${x.name || '________________'}
${x.phone || ''}`,
  over: (a, b, l) => `मापे गए ${b} वाहनों में से ${a} वाहन ${l} किमी/घंटा की सीमा से ऊपर थे।`,
  wait: (s, m) => `पैदल सड़क पार करने वाले को सुरक्षित अंतर के लिए लगभग ${s} सेकंड, और कभी ${m} सेकंड तक रुकना पड़ता है।`,
};

const MR = {
  who: { car: 'एक कार', motorcycle: 'एक दुचाकी', bicycle: 'एक सायकल', bus: 'एक बस', truck: 'एक ट्रक', person: 'एक पादचारी' },
  say: {
    wrong_way: (w, f, d) => `${w} ${d} सेकंद विरुद्ध दिशेने, सुमारे ${f.speed} किमी/तास वेगाने चालली`.replace(/ट्रक(.*)चालली/, 'ट्रक$1चालला'),
    stalled: (w, f, d) => `${w} ${d} सेकंद रस्त्यावर उभी होती${f.overtaken ? ' आणि इतरांना वळसा घालून जावे लागले' : ''}`.replace(/ट्रक(.*)उभी होती/, 'ट्रक$1उभा होता'),
    speeding: (w, f) => `${w} सुमारे ${f.speed} किमी/तास वेगाने गेली${f.limit ? `, येथे मर्यादा ${f.limit} किमी/तास आहे` : ', इतर वाहनांपेक्षा खूप जास्त वेगाने'}`.replace(/ट्रक(.*)गेली/, 'ट्रक$1गेला'),
    hard_brake: (w, f, d, o, c) => `${{ car: 'एका कारला', motorcycle: 'एका दुचाकीला', bicycle: 'एका सायकलला', bus: 'एका बसला', truck: 'एका ट्रकला' }[c]} अचानक ब्रेक लावावा लागला, वेग ${f.from} वरून ${f.to} किमी/तास झाला`,
    weaving: (w) => `${w} इतर वाहनांमधून नागमोडी चालली`.replace(/ट्रक(.*)चालली/, 'ट्रक$1चालला'),
    near_miss: (w, f, d, o) => `${w} आणि ${o} यांची टक्कर थोडक्यात टळली (फक्त ${f.ttc} सेकंदांचे अंतर)`,
    person_on_road: (w, f, d, o) => `एक पादचारी वाहनांच्या लेनमध्ये होता आणि ${o} त्याच्यापासून सुमारे ${f.ttc} सेकंद दूर होती`.replace(/ट्रक(.*)होती$/, 'ट्रक$1होता'),
    unusual: (w) => `${w} असामान्य आणि कदाचित धोकादायक पद्धतीने चालली`.replace(/ट्रक(.*)चालली/, 'ट्रक$1चालला'),
  },
  ask: {
    wrong_way: 'विरुद्ध दिशेने जाण्यासाठी वापरला जाणारा दुभाजकातील कट बंद करावा किंवा जवळ योग्य यू-टर्न द्यावा',
    stalled: 'हा भाग उभ्या वाहनांपासून मोकळा ठेवावा आणि नो-पार्किंग जाहीर करावा',
    speeding: 'वेग कमी करण्यासाठी उंच क्रॉसिंग, रंबल स्ट्रिप किंवा स्पीड कॅमेरा बसवावा',
    hard_brake: 'येथील खड्डे, खुणा नसलेले गतिरोधक किंवा न दिसणारी वळणे तपासावीत',
    weaving: 'या वेळेत गस्त ठेवावी',
    near_miss: 'या ठिकाणी सिग्नल किंवा झेब्रा क्रॉसिंगची सोय करावी',
    person_on_road: 'पदपथ मोकळा आणि दुरुस्त करावा, म्हणजे लोकांना रस्त्यावरून चालावे लागणार नाही',
  },
  law: (n) => ` (मोटार वाहन अधिनियम 1988, कलम ${n})`,
  write: (x) => `प्रति,
प्रभारी अधिकारी
${x.office || 'वाहतूक पोलीस'}

विषय: ${x.place} येथील धोकादायक वाहतूक

महोदय/महोदया,

मी ${x.place} बद्दल लिहीत आहे. या रस्त्याच्या ${x.secs} सेकंदांच्या व्हिडिओची${x.date ? ` (दिनांक ${x.date})` : ''} तपासणी प्रत्येक वाहनावर लक्ष ठेवणाऱ्या संगणक प्रोग्रामने केली. एवढ्या कमी वेळात पुढील गोष्टी आढळल्या:

${x.items}
${x.extra}
आपणास विनंती आहे की:

${x.asks}

व्हिडिओ आणि छायाचित्रे माझ्याकडे उपलब्ध आहेत. वेग हा व्हिडिओवरून काढलेला अंदाज आहे, प्रमाणित स्पीड गनने मोजलेला नाही.

आपला/आपली विश्वासू,
${x.name || '________________'}
${x.phone || ''}`,
  over: (a, b, l) => `मोजलेल्या ${b} वाहनांपैकी ${a} वाहने ${l} किमी/तास मर्यादेपेक्षा वेगात होती.`,
  wait: (s, m) => `पायी रस्ता ओलांडणाऱ्याला सुरक्षित संधीसाठी सुमारे ${s} सेकंद, तर कधी ${m} सेकंदांपर्यंत थांबावे लागते.`,
};

export const LANGS = { en: ['English', EN], mr: ['मराठी', MR], hi: ['हिन्दी', HI] };

export function letter(lang, check, r, form) {
  const L = LANGS[lang][1], use = r.incidents.filter((e) => e.feedback !== false);
  const rank = [...use].sort((a, b) => b.severity - a.severity || b.confidence - a.confidence).slice(0, 8).sort((a, b) => a.start - b.start);
  const cap = (s) => s[0].toUpperCase() + s.slice(1);
  const items = rank.map((e, i) => {
    const d = Math.max(1, Math.round(e.end - e.start)), who = L.who[e.cls], other = L.who[e.other_cls] || '';
    return `${i + 1}. ${at(e.start)}  ${cap(L.say[e.type](who, e.facts, d, other, e.cls))}${LAW[e.type] ? L.law(LAW[e.type]) : ''}`;
  }).join('\n');
  const kinds = [...new Set(rank.map((e) => e.type))].filter((k) => L.ask[k]);
  const extra = [];
  if (r.speed?.over > 2) extra.push(L.over(r.speed.over, r.speed.vehicles, r.limit));
  if (r.crossing && r.crossing.typical_wait > 8) extra.push(L.wait(Math.round(r.crossing.typical_wait), Math.round(r.crossing.longest_wait)));
  return L.write({ place: check.place, secs: Math.round(r.clip.seconds), date: form.date, office: form.office, name: form.name, phone: form.phone,
    items, extra: extra.length ? `\n${extra.join('\n')}\n` : '', asks: kinds.map((k) => `- ${L.ask[k]}`).join('\n') });
}
