"""Canonical isolated-word MSA pronunciations in Halabi-style tokens.
References are prompt text only, never the pronunciation label.
Short-vowel and emphasis variants are normalized for edit alignment.
"""
import unicodedata

# Hand-curated isolated-word readings for the frozen 100-word vocabulary.
# Initial alif in article, assimilation and pausal forms are represented explicitly.
LEXICON = {
"ارجوك":"< a r j uu k", "أرجوك":"< a r j uu k", "أستطيع":"< a s t a T ii E",
"آسف":"< aa s i f", "آسفة":"< aa s i f a", "اسم":"< i s m", "أصدقاء":"< a S d i q aa <",
"أعلم":"< a E l a m", "الأرض":"< a l < a r D", "الأسبوع":"< a l < u s b uu E",
"الأطفال":"< a l < a T f aa l", "الباب":"< a l b aa b", "البحر":"< a l b a H r",
"البيت":"< a l b a y t", "التحدث":"< a tt a H a dd u th",
"الجميع":"< a l j a m ii E", "الحقيقة":"< a l H a q ii q a", "الحياة":"< a l H a y aa",
"الخير":"< a l x a y r", "الذهاب":"< a ** a h aa b", "الرجال":"< a rr i j aa l",
"الرئيس":"< a rr a < ii s", "الزواج":"< a zz a w aa j", "الساعة":"< a ss aa E a",
"السماء":"< a ss a m aa <", "السيارة":"< a ss a yy aa r a", "الشارع":"< a $$ aa r i E",
"الشرطة":"< a $$ u r T a", "الشمس":"< a $$ a m s", "الصباح":"< a SS a b aa H",
"الطبيب":"< a TT a b ii b", "الطريق":"< a TT a r ii q", "الطعام":"< a TT a E aa m",
"الطفل":"< a TT i f l", "العالم":"< a l E aa l a m", "العشاء":"< a l E a sh aa <",
"الفتي":"< a l f a t aa", "القائد":"< a l q aa < i d", "الكتاب":"< a l k i t aa b",
"الكلام":"< a l k a l aa m", "اللقاء":"< a ll i q aa <", "الله":"< a ll aa h",
"الليل":"< a ll a y l", "الليلة":"< a ll a y l a", "ألم":"< a l a m",
"الماء":"< a l m aa <", "المال":"< a l m aa l", "المدرسة":"< a l m a d r a s a",
"المدينة":"< a l m a d ii n a", "المرأة":"< a l m a r < a", "المنزل":"< a l m a n z i l",
"النار":"< a nn aa r", "الناس":"< a nn aa s", "النساء":"< a nn i s aa <",
"النقود":"< a nn u q uu d", "الهاتف":"< a l h aa t i f", "الواقع":"< a l w aa q i E",
"الوقت":"< a l w a q t", "اليوم":"< a l y a w m", "أمي":"< u mm ii",
"انتظر":"< i n t a Z i r", "بالضبط":"b i DD a b T", "بالطبع":"b i TT a b E",
"بخير":"b i x a y r", "تعال":"t a E aa l", "جميل":"j a m ii l", "جيدة":"j a yy i d a",
"حالك":"H aa l u k", "حياة":"H a y aa", "دكتور":"d u k t uu r", "رائع":"r aa < i E",
"رجل":"r a j u l", "رسالة":"r i s aa l a", "رقم":"r a q m", "ساعة":"s aa E a",
"سنة":"s a n a", "شخص":"$ a x S", "شكراً":"$ u k r a n", "صباح":"S a b aa H",
"صحيح":"S a H ii H", "صديقي":"S a d ii q ii", "طريق":"T a r ii q", "عام":"E aa m",
"عائلة":"E aa < i l a", "عظيم":"E a Z ii m", "عمل":"E a m a l", "غرفة":"g u r f a",
"فتاة":"f a t aa", "فريق":"f a r ii q", "كبيرة":"k a b ii r a", "لحظة":"l a H Z a",
"للغاية":"l i l g aa y a", "مدينة":"m a d ii n a", "مرحباً":"m a r H a b a n",
"مساء":"m a s aa <", "مكتب":"m a k t a b", "نظرة":"n a Z r a",
"نعم":"n a E a m", "نهاية":"n i h aa y a", "ولد":"w a l a d",
}
# The model accepts both $ and sh; normalize them. Preserve H/h, S/s.
VOWELS = {"a","aa","A","AA","i","ii","I","II","u","uu","U","UU","e","ee","E","EE","AH","ah"}
# E is Arabic ayn in the Halabi inventory, not a vowel; e is a vowel if emitted.
VOWELS -= {"E","EE"}
TARGET = {"H":"h","h":"H","S":"s","s":"S"}
GEMINATES = {"$$":"$","**":"*","<<":"<","^^":"v","sh":"$","th":"v","^":"v"}
def normalize(token):
    if token in GEMINATES:
        return GEMINATES[token]
    if token in VOWELS:
        return token.lower()
    if len(token)==2 and token[0]==token[1]:
        return token[0]
    return token
def canonical(text):
    if text in LEXICON:
        return [normalize(t) for t in LEXICON[text].split()]
    stripped = "".join(c for c in unicodedata.normalize("NFC", text) if not unicodedata.combining(c))
    for word, phones in LEXICON.items():
        if "".join(c for c in word if not unicodedata.combining(c)) == stripped:
            return [normalize(t) for t in phones.split()]
    raise ValueError(f"No canonical reference for {text!r}; add a verified pronunciation.")
