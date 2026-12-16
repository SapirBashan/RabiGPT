#!/usr/bin/env python3
"""Generates benchmark_questions.json with 100 academic questions across 20 topics."""

import json
from pathlib import Path

QUESTIONS = [
    # 1. Education & Academic Degrees (1-8)
    {"id": "Q001", "q": "האם כדאי ללמוד לתואר שני באוניברסיטה?", "cat": "academic_degrees", "split": "dev", "gold": [{"letter_id": "rh-3dh947ej", "grade": 3, "status": "verified"}]},
    {"id": "Q002", "q": "מה דעת הרבי על לימודים אקדמיים לתואר?", "cat": "academic_degrees", "split": "dev", "gold": [{"letter_id": "rh-3dh947ej", "grade": 2, "status": "provisional"}]},
    {"id": "Q003", "q": "האם להמשיך ללימודי מוסמך או להתחיל לעבוד?", "cat": "academic_degrees", "split": "test", "gold": []},
    {"id": "Q004", "q": "האם כדאי ללמוד באוניברסיטה או במכללה?", "cat": "academic_degrees", "split": "test", "gold": []},
    {"id": "Q005", "q": "האם מותר ללמוד חכמות חיצוניות ומדעים?", "cat": "education", "split": "dev", "gold": [{"letter_id": "rh-3qz5136p", "grade": 2, "status": "provisional"}]},
    {"id": "Q006", "q": "האם ללמוד מקצוע טכנולוגי והנדסה?", "cat": "education", "split": "dev", "gold": []},
    {"id": "Q007", "q": "התלבטות האם ללמוד ראיית חשבון ועריכת דין", "cat": "education", "split": "test", "gold": []},
    {"id": "Q008", "q": "האם כדאי ללמוד רפואה?", "cat": "education", "split": "test", "gold": []},

    # 2. Career & Employment (9-16)
    {"id": "Q009", "q": "האם כדאי לעזוב עבודה יציבה בשביל עבודה עם יותר כסף?", "cat": "employment", "split": "dev", "gold": [{"letter_id": "rh-5j0wjj7n", "grade": 3, "status": "verified"}, {"letter_id": "rh-f5m25k4j", "grade": 2, "status": "verified"}]},
    {"id": "Q010", "q": "מעבר מקום עבודה בשביל משכורת גבוהה יותר", "cat": "employment", "split": "dev", "gold": [{"letter_id": "rh-5j0wjj7n", "grade": 2, "status": "provisional"}]},
    {"id": "Q011", "q": "האם לשנות מקצוע ומשרה באמצע החיים?", "cat": "employment", "split": "test", "gold": []},
    {"id": "Q012", "q": "הצעת עבודה חדשה עם שכר גבוה אך שעות רבות", "cat": "employment", "split": "test", "gold": []},
    {"id": "Q013", "q": "קושי במציאת פרנסה והסתדרות בעבודה", "cat": "financial_difficulties", "split": "dev", "gold": []},
    {"id": "Q014", "q": "חובות כספיים ודאגות פרנסה בבית", "cat": "financial_difficulties", "split": "dev", "gold": []},
    {"id": "Q015", "q": "האם לקחת שותף בעסק מסחרי?", "cat": "career_decisions", "split": "test", "gold": []},
    {"id": "Q016", "q": "האם להשקיע בנדל\"ן ומסחר?", "cat": "career_decisions", "split": "test", "gold": []},

    # 3. Marriage & Family (17-24)
    {"id": "Q017", "q": "התלבטות בהצעת שידוך ונישואין", "cat": "marriage", "split": "dev", "gold": []},
    {"id": "Q018", "q": "כיצד לבחור בן זוג לנישואין?", "cat": "marriage", "split": "dev", "gold": []},
    {"id": "Q019", "q": "ספקות והיסוסים לפני חתונה וסגירת שידוך", "cat": "marriage", "split": "test", "gold": []},
    {"id": "Q020", "q": "עצה לשלום בית והבנה הדדית בין בני זוג", "cat": "family_relationships", "split": "dev", "gold": []},
    {"id": "Q021", "q": "חילוקי דעות ומריבות בשלום בית", "cat": "family_relationships", "split": "test", "gold": []},
    {"id": "Q022", "q": "יחסים מתוחים עם הורים וחמות", "cat": "family_relationships", "split": "dev", "gold": []},
    {"id": "Q023", "q": "כיבוד אב ואם כאשר ההורים דורשים דברים מנוגדים", "cat": "family_relationships", "split": "test", "gold": []},
    {"id": "Q024", "q": "התערבות הורים בחיי הנישואין של ילדיהם", "cat": "family_relationships", "split": "test", "gold": []},

    # 4. Raising Children & Chinuch (25-32)
    {"id": "Q025", "q": "עצות בחינוך ילדים לתורה ויראת שמיים", "cat": "raising_children", "split": "dev", "gold": []},
    {"id": "Q026", "q": "התמודדות עם ילד מרדן שאינו מקשיב", "cat": "raising_children", "split": "dev", "gold": []},
    {"id": "Q027", "q": "בחירת מוסד לימודים ובית ספר יסודי לילדים", "cat": "jewish_education", "split": "test", "gold": []},
    {"id": "Q028", "q": "חינוך בנות והשקעה בלימודי קודש", "cat": "jewish_education", "split": "dev", "gold": []},
    {"id": "Q029", "q": "ילד שמתקשה בלימודים ובריכוז", "cat": "raising_children", "split": "test", "gold": []},
    {"id": "Q030", "q": "סבלנות ואיפוק של הורים בחינוך", "cat": "raising_children", "split": "dev", "gold": []},
    {"id": "Q031", "q": "שליחת ילד ללמוד בפנימייה רחוק מהבית", "cat": "jewish_education", "split": "test", "gold": []},
    {"id": "Q032", "q": "השפעת הסביבה והחברים על הילדים", "cat": "raising_children", "split": "dev", "gold": []},

    # 5. Torah Study & Spiritual Growth (33-40)
    {"id": "Q033", "q": "חלוקת הזמן בין לימוד נגלה לחסידות", "cat": "torah_study", "split": "dev", "gold": []},
    {"id": "Q034", "q": "האם להישאר עוד שנה בישיבה או לצאת לחיים?", "cat": "torah_study", "split": "test", "gold": []},
    {"id": "Q035", "q": "קביעות עתים לתורה לאדם עובד", "cat": "torah_study", "split": "dev", "gold": []},
    {"id": "Q036", "q": "לימוד חת\"ת ורמב\"ם יומי", "cat": "torah_study", "split": "dev", "gold": []},
    {"id": "Q037", "q": "הבנת סוגיות עמוקות בתלמוד ובקבלה", "cat": "torah_study", "split": "test", "gold": []},
    {"id": "Q038", "q": "שכחת הלימוד וסגולה לזיכרון בתורה", "cat": "torah_study", "split": "dev", "gold": []},
    {"id": "Q039", "q": "עניין כתיבת חידושי תורה והדפסתם", "cat": "torah_study", "split": "test", "gold": []},
    {"id": "Q040", "q": "לימוד תורה מתוך שמחה וחשק", "cat": "torah_study", "split": "dev", "gold": []},

    # 6. Faith & Philosophy (41-48)
    {"id": "Q041", "q": "חכמת התכונה אצל הרמב\"ם והאסטרונומיה", "cat": "faith_philosophy", "split": "dev", "gold": [{"letter_id": "rh-3qz5136p", "grade": 3, "status": "verified"}]},
    {"id": "Q042", "q": "באיזו איגרת מריגה שאל הרבי על חכמת התכונה אצל הרמב\"ם?", "cat": "faith_philosophy", "split": "dev", "gold": [{"letter_id": "rh-3qz5136p", "grade": 3, "status": "verified"}]},
    {"id": "Q043", "q": "אמונה והשגחה פרטית בעולם ובטבע", "cat": "faith_philosophy", "split": "test", "gold": []},
    {"id": "Q044", "q": "התמודדות עם שאלות באמונה וספקות פילוסופיים", "cat": "faith_philosophy", "split": "dev", "gold": []},
    {"id": "Q045", "q": "היחס בין מדע ותורה בעניין גיל העולם", "cat": "faith_philosophy", "split": "test", "gold": []},
    {"id": "Q046", "q": "בריאת העולם והתפתחות הבריאה", "cat": "faith_philosophy", "split": "dev", "gold": []},
    {"id": "Q047", "q": "ביטחון בהשם יתברך בזמנים קשים", "cat": "faith_philosophy", "split": "test", "gold": []},
    {"id": "Q048", "q": "משמעות הייסורים והצרות בעולם", "cat": "faith_philosophy", "split": "dev", "gold": []},

    # 7. Personal Difficulties & Emotional Well-being (49-56)
    {"id": "Q049", "q": "התמודדות עם מרה שחורה ועצבות ודאגות", "cat": "personal_difficulties", "split": "dev", "gold": []},
    {"id": "Q050", "q": "עצה להתגבר על חרדה ופחדים פנימיים", "cat": "personal_difficulties", "split": "dev", "gold": []},
    {"id": "Q051", "q": "חוסר ביטחון עצמי והרגשת נחיתות", "cat": "personal_difficulties", "split": "test", "gold": []},
    {"id": "Q052", "q": "עבודה על מידת הכעס והקפדה", "cat": "personal_difficulties", "split": "dev", "gold": []},
    {"id": "Q053", "q": "מחשבות טורדניות ובלבול המוחין", "cat": "personal_difficulties", "split": "test", "gold": []},
    {"id": "Q054", "q": "חיזוק השמחה והאופטימיות בחיי היום יום", "cat": "personal_difficulties", "split": "dev", "gold": []},
    {"id": "Q055", "q": "התגברות על ייאוש ואכזבה מכישלון", "cat": "personal_difficulties", "split": "test", "gold": []},
    {"id": "Q056", "q": "שלוות הנפש ומנוחת הנפש", "cat": "personal_difficulties", "split": "dev", "gold": []},

    # 8. Health & Medical Decisions (57-64)
    {"id": "Q057", "q": "עצה בעניין טיפול רפואי וחוות דעת רופאים", "cat": "health", "split": "dev", "gold": []},
    {"id": "Q058", "q": "בדיקת תפילין ומזוזות בעת מחלה", "cat": "health", "split": "dev", "gold": []},
    {"id": "Q059", "q": "האם לעבור ניתוח רפואי או להמתין?", "cat": "health", "split": "test", "gold": []},
    {"id": "Q060", "q": "פנייה לשני רופאים מומחים וקבלת דעתם", "cat": "health", "split": "dev", "gold": []},
    {"id": "Q061", "q": "בריאות הנפש ופנייה לרופא פסיכיאטר", "cat": "health", "split": "test", "gold": []},
    {"id": "Q062", "q": "סגולה וברכה לרפואה שלמה", "cat": "health", "split": "dev", "gold": []},
    {"id": "Q063", "q": "שמירה על בריאות הגוף ותזונה נכונה", "cat": "health", "split": "test", "gold": []},
    {"id": "Q064", "q": "לידה קלה ובריאות האם והוולד", "cat": "health", "split": "dev", "gold": []},

    # 9. Community & Shlichus (65-72)
    {"id": "Q065", "q": "יציאה לשליחות ופתיחת בית חב\"ד", "cat": "community", "split": "dev", "gold": []},
    {"id": "Q066", "q": "עבודה ציבורית ועסקנות למען הכלל", "cat": "community", "split": "test", "gold": []},
    {"id": "Q067", "q": "התמודדות עם קשיים והתנגדות בשליחות", "cat": "community", "split": "dev", "gold": []},
    {"id": "Q068", "q": "קירוב רחוקים והפצת יהדות באהבת ישראל", "cat": "community", "split": "test", "gold": []},
    {"id": "Q069", "q": "השפעה על הסביבה בעיר מגורים", "cat": "community", "split": "dev", "gold": []},
    {"id": "Q070", "q": "גיוס כספים וצדקה למוסדות תורה", "cat": "community", "split": "test", "gold": []},
    {"id": "Q071", "q": "אחריות הקהילה כלפי נזקקים", "cat": "community", "split": "dev", "gold": []},
    {"id": "Q072", "q": "פעילות עם נוער וצעירים בקירוב", "cat": "community", "split": "test", "gold": []},

    # 10. Religious Observance & Mitzvot (73-80)
    {"id": "Q073", "q": "הידור במצוות תפילין וציצית", "cat": "religious_observance", "split": "dev", "gold": []},
    {"id": "Q074", "q": "שמירת שבת וכבוד שבת קודש", "cat": "religious_observance", "split": "test", "gold": []},
    {"id": "Q075", "q": "הקפדה על כשרות המאכלים והידורים", "cat": "religious_observance", "split": "dev", "gold": []},
    {"id": "Q076", "q": "טהרת המשפחה וצניעות הבית", "cat": "religious_observance", "split": "test", "gold": []},
    {"id": "Q077", "q": "נתינת צדקה ומעשר כספים", "cat": "religious_observance", "split": "dev", "gold": []},
    {"id": "Q078", "q": "כוונה בתפילה ומניעת מחשבות זרות", "cat": "religious_observance", "split": "test", "gold": []},
    {"id": "Q079", "q": "קריאת תהילים בכל יום וחלוקתו", "cat": "religious_observance", "split": "dev", "gold": []},
    {"id": "Q080", "q": "הכנה לחגי ישראל ומועדי השנה", "cat": "religious_observance", "split": "test", "gold": []},

    # 11. Historical Hebrew Vocabulary & Paraphrases (81-88)
    {"id": "Q081", "q": "עניין הסתדרות במשרה ושינוי מקום פרנסה", "cat": "historical_vocabulary", "split": "dev", "gold": []},
    {"id": "Q082", "q": "הטבה גשמית ושכר עבודה מרובה", "cat": "historical_vocabulary", "split": "dev", "gold": []},
    {"id": "Q083", "q": "לימודים במוסד להשכלה גבוהה ומדע", "cat": "historical_vocabulary", "split": "test", "gold": []},
    {"id": "Q084", "q": "השתדלות בדרכי הטבע לעומת ביטחון", "cat": "historical_vocabulary", "split": "dev", "gold": []},
    {"id": "Q085", "q": "בעניין מכתבו ודרישת שלום", "cat": "historical_vocabulary", "split": "test", "gold": []},
    {"id": "Q086", "q": "איגרת קודש בעניין חיזוק המוסדות", "cat": "historical_vocabulary", "split": "dev", "gold": []},
    {"id": "Q087", "q": "עניין מאסטער ולימודי תעודה", "cat": "historical_vocabulary", "split": "test", "gold": []},
    {"id": "Q088", "q": "שאלת חכמת התכונה ותנועת גרמי השמיים", "cat": "historical_vocabulary", "split": "dev", "gold": [{"letter_id": "rh-3qz5136p", "grade": 3, "status": "verified"}]},

    # 12. Negative Controls & Nonce Queries (89-100)
    {"id": "Q089", "q": "מה יהיה מזג האוויר בתל אביב מחר?", "cat": "negative_control", "split": "dev", "gold": []},
    {"id": "Q090", "q": "מה תחזית מזג האוויר לשבוע הקרוב בירושלים?", "cat": "negative_control", "split": "test", "gold": []},
    {"id": "Q091", "q": "תוצאות משחק הכדורגל אתמול בערב", "cat": "negative_control", "split": "dev", "gold": []},
    {"id": "Q092", "q": "איך להכין פיצה איטלקית בבית בתנור?", "cat": "negative_control", "split": "dev", "gold": []},
    {"id": "Q093", "q": "מחירי הדלק והנפט בעולם היום", "cat": "negative_control", "split": "test", "gold": []},
    {"id": "Q094", "q": "איזה רכב כדאי לקנות לנסיעות ארוכות?", "cat": "negative_control", "split": "dev", "gold": []},
    {"id": "Q095", "q": "טיסות זולות ללונדון ופריז בקיץ", "cat": "negative_control", "split": "test", "gold": []},
    {"id": "Q096", "q": "הוראות התקנה של מערכת הפעלה לינוקס", "cat": "negative_control", "split": "dev", "gold": []},
    {"id": "Q097", "q": "חדשות טכנולוגיה ובינה מלאכותית", "cat": "negative_control", "split": "test", "gold": []},
    {"id": "Q098", "q": "zyxwvq fzkwpq blort grmph", "cat": "nonce_control", "split": "dev", "gold": []},
    {"id": "Q099", "q": "אבגדהוז חטיכלמ נסעפצ קרשת", "cat": "nonce_control", "split": "dev", "gold": []},
    {"id": "Q100", "q": "qwertyuiop asdfghjkl zxcvbnm", "cat": "nonce_control", "split": "test", "gold": []}
]

def main():
    out = Path("benchmark_questions.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "version": "1.0",
            "total_questions": len(QUESTIONS),
            "dev_count": sum(1 for q in QUESTIONS if q["split"] == "dev"),
            "test_count": sum(1 for q in QUESTIONS if q["split"] == "test"),
            "questions": QUESTIONS
        }, f, indent=2, ensure_ascii=False)
    print(f"Generated {len(QUESTIONS)} benchmark questions in {out}")

if __name__ == "__main__":
    main()
