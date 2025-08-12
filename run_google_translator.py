import os
import json
import time
import argparse
import google.cloud.translate_v2 as translate


# Setup Google Translate client
def setup_google_translate_client() -> translate.Client:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "google_credentials.json"
    return translate.Client()


def translate_text(
    text: str,
    target_language: str = "en",
    source_language: str = "th",
    client: translate.Client = None
) -> str:
    """Translates a given text into the specified target language.

    Args:
        text: The text to translate.
        target_language: The ISO 639 language code to translate the text into
                         (e.g., 'en' for English, 'es' for Spanish).
        source_language: The ISO 639 language code of the input text
                         (e.g., 'th' for Thai).
        client: Google Translate client instance.

    Returns:
        The translated text as a string.
    """
    try:
        result = client.translate(
            values=[text],
            target_language=target_language,
            source_language=source_language
        )
        return result[0]['translatedText']
    except Exception as e:
        return f"[ERROR] {str(e)}"


def main():
    parser = argparse.ArgumentParser(
        description="Thai-to-English translation using Google Translate"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save output JSON file",
    )

    args = parser.parse_args()

    client = setup_google_translate_client()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    for i, sample in enumerate(data):
        print(f"\n🔄 Processing sample {i+1}/{len(data)}")
        t_start = time.time()
        translation = translate_text(sample["thai"], client=client)
        t_end = time.time()

        sample["english"] = translation
        sample["time_second"] = round(t_end - t_start, 3)

        print(f"TH: {sample['thai']}")
        print(f"EN: {translation}")
        print(f"⏱ Time: {sample['time_second']}s")

    out_path = args.output or args.input
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"\n✅ Results saved to: {out_path}")


if __name__ == "__main__":
    main()
