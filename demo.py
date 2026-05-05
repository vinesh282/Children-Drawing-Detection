#!/usr/bin/env python3
"""
demo_nazar.py - Demo script for Nazar.ai child drawing analysis

Usage:
    python demo_nazar.py <image_path> [--json] [--verbose]
    python demo_nazar.py               (will prompt for image path)
"""

import sys
import os
import json
import argparse
from drawing import analyze_child_drawing


def format_rgb(rgb_list):
    """Convert RGB list to readable string, e.g., '(255, 200, 100)'"""
    return f"({rgb_list[0]}, {rgb_list[1]}, {rgb_list[2]})"


def print_report(result, verbose=False):
    """Pretty-print the analysis report to console."""
    print("\n" + "=" * 70)
    print("🎨 NAZAR.AI - CHILD DRAWING ANALYSIS REPORT")
    print("=" * 70)

    # Dominant colors
    print("\n📌 DOMINANT COLORS:")
    for i, color in enumerate(result['dominant_colors'], 1):
        rgb = color['rgb']
        prop = color['proportion'] * 100
        bar = "█" * int(prop / 2) + "░" * (50 - int(prop / 2))
        rgb_str = format_rgb(rgb)
        print(f"   {i}. {rgb_str:<15} {prop:5.1f}% {bar}")

    # Darkness score
    print(f"\n🌑 DARKNESS SCORE: {result['darkness_score']:.1f} / 100")
    if result['darkness_score'] > 60:
        print("   ⚠️  High dark color usage — possible emotional distress")
    elif result['darkness_score'] > 30:
        print("   ⚠️  Moderate dark color usage — further observation suggested")
    else:
        print("   ✓ Low dark color usage — generally positive")

    # Figure size
    print(f"\n👤 FIGURE SIZE ANALYSIS:")
    print(f"   Figure occupies {result['figure_area_percent']:.1f}% of total drawing area")
    if result['small_figure_flag']:
        print("   ⚠️  SMALL FIGURE detected (<10%) — possible low self-esteem or insecurity")
    else:
        print("   ✓ Normal figure size — no concerns from size alone")

    # Missing structural elements
    print(f"\n🧩 MISSING STRUCTURAL ELEMENTS:")
    missing = result['missing_features']
    if missing:
        for feature in missing:
            print(f"   ✗ {feature}")
        print("   → May indicate emotional withdrawal or developmental concerns")
    else:
        print("   ✓ All major body parts present (head, arms, legs, torso)")

    # Emotion classification
    emotion_data = result['emotion']
    emotion = emotion_data['primary'].upper()
    confidence = emotion_data['confidence'] * 100
    scores = emotion_data['scores']

    print(f"\n😊 EMOTION CLASSIFICATION:")
    print(f"   Primary emotion: {emotion} (confidence {confidence:.0f}%)")
    print(f"   Scores: Happy={scores['happy']}, Sad={scores['sad']}, Angry={scores['angry']}")

    if emotion == "HAPPY":
        print("   → Positive emotional state likely")
    elif emotion == "SAD":
        print("   → Potential sadness or low mood — consider conversation")
    elif emotion == "ANGRY":
        print("   → Possible frustration or anger — further exploration advised")

    # Summary
    print("\n📝 SUMMARY:")
    print(f"   {result['summary']}")

    # Verbose: show raw scores & technical details
    if verbose:
        print("\n🔬 TECHNICAL DETAILS (verbose):")
        print(f"   Dark pixel ratio: {result['darkness_score']:.1f}%")
        print(f"   Figure contour area: {result['figure_area_percent']:.2f}% of image")
        print(f"   Emotion score dict: {scores}")
        print(f"   Missing count: {len(missing)}")

    print("\n" + "=" * 70)
    print("💡 Note: This is an AI-based screening tool, not a clinical diagnosis.")
    print("   Consult a child psychologist or art therapist for professional advice.")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Nazar.ai - Analyze children's drawings for emotional signals",
        usage="python demo_nazar.py <image_path> [--json] [--verbose]"
    )
    parser.add_argument("image_path", nargs="?", help="Path to the child's drawing image (JPG, PNG, etc.)")
    parser.add_argument("--json", action="store_true", help="Save full JSON output to file")
    parser.add_argument("--verbose", action="store_true", help="Show technical details")
    args = parser.parse_args()

    # Get image path (from argument or prompt)
    image_path = args.image_path
    if not image_path:
        print("📁 No image path provided via command line.")
        image_path = input("Enter the path to the child's drawing image: ").strip()
        if not image_path:
            print("❌ No image path provided. Exiting.")
            sys.exit(1)

    # Check if file exists
    if not os.path.isfile(image_path):
        print(f"❌ File not found: {image_path}")
        sys.exit(1)

    try:
        print(f"\n🔍 Analyzing drawing: {image_path}")
        print("   (This may take a few seconds...)\n")

        result = analyze_child_drawing(image_path)

        print_report(result, verbose=args.verbose)

        # Save JSON if requested
        if args.json:
            json_out = image_path.rsplit('.', 1)[0] + "_analysis.json"
            with open(json_out, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n💾 Full JSON report saved to: {json_out}")

    except Exception as e:
        print(f"\n❌ Analysis failed: {e}")
        print("\nMake sure you have installed the required libraries:")
        print("   pip install opencv-python numpy")
        print("   Also ensure 'nazar_core.py' is in the same directory.")
        sys.exit(1)


if __name__ == "__main__":
    main()