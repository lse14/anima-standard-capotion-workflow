from __future__ import annotations

import sys
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

from PIL import Image, ImageCms, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers" / "policy" / "src"))

from anima_policy_worker.quality_images import prepare_jtp3_image


class QualityImageTests(unittest.TestCase):
    def test_clip_tall_input_uses_bounded_equivalent_center_crop_and_preserves_rgb(self):
        from anima_policy_worker import quality_images

        def crop(image):
            image = image.convert("RGB")
            w, h = image.size
            length = 224 * max(w, h) // min(w, h)
            start = int(round((length - 224) / 2))
            if w > h:
                size, box = (length, 224), (start, 0, start+224, 224)
            else:
                size, box = (224, length), (0, start, 224, start+224)
            return image.resize(size, Image.Resampling.BICUBIC).crop(box).tobytes()

        source = Image.new("RGB", (512, 768))
        self.assertIs(quality_images.prepare_clip_image(source), source)
        # Force the same code path on small inputs to compare every output pixel.
        with patch.object(quality_images, "MAX_SCORING_PIXELS", 500_000):
            for size in ((1, 35), (34, 1), (7, 203), (240, 12), (264, 11880), (4928, 224)):
                with self.subTest(size=size):
                    image = Image.frombytes("RGBA", size, Random(7).randbytes(size[0] * size[1] * 4))
                    image.putalpha(0)
                    actual = quality_images.prepare_clip_image(image)
                    self.assertEqual(actual.mode, "RGB")
                    self.assertLess(max(actual.size), 10*min(size))
                    self.assertEqual(crop(image), crop(actual))
        for size in ((1, 100_000), (100_000, 1)):
            actual = quality_images.prepare_clip_image(Image.new("RGB", size, "red"))
            self.assertLess(max(actual.size), 10)
            self.assertEqual(actual.getpixel((0, 0)), (255, 0, 0))

    def test_unusable_icc_profile_falls_back_to_original_pixels(self):
        for mode, profile in (("L", "sRGB"), ("P", "sRGB"), ("RGB", "LAB")):
            with self.subTest(mode=mode):
                image = Image.linear_gradient("L").convert(mode)
                image.info["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile(profile)).tobytes()
                expected = image.convert("RGB")
                self.assertEqual(expected.tobytes(), prepare_jtp3_image(image).tobytes())

    def test_palette_icc_uses_colors_not_palette_indexes_and_preserves_transparency(self):
        source = Image.linear_gradient("L").convert("P")
        source.info.update(transparency=127, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        black = Image.new("RGBA", source.size, (0, 0, 0, 255))
        expected = Image.alpha_composite(black, source.convert("RGBA")).convert("RGB")
        with patch.object(ImageCms, "profileToProfile", wraps=ImageCms.profileToProfile) as convert:
            actual = prepare_jtp3_image(source)
        self.assertEqual(convert.call_args.args[0].mode, "RGBA")
        self.assertEqual(expected.tobytes(), actual.tobytes())
        self.assertEqual(source.mode, "P")

    def test_valid_icc_profile_keeps_the_color_transform(self):
        image = Image.linear_gradient("L").convert("RGB")
        image.info["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with patch.object(ImageCms, "profileToProfile", wraps=ImageCms.profileToProfile) as convert:
            self.assertEqual(image.tobytes(), prepare_jtp3_image(image).tobytes())
        self.assertEqual(convert.call_count, 1)

    def test_jtp3_alpha_blends_on_black_for_all_opacities_without_a_second_canvas(self):
        source = Image.frombytes("RGBA", (256, 256), bytes(
            channel for a in range(256) for x in range(256) for channel in (x, 255 - x, 42, a)
        ))
        before = source.tobytes()
        reference = Image.alpha_composite(Image.new("RGBA", source.size, (0, 0, 0, 255)), source).convert("RGB")
        with patch.object(Image, "alpha_composite", wraps=Image.alpha_composite) as composite:
            actual = prepare_jtp3_image(source)
        self.assertEqual(actual.mode, "RGB")
        self.assertEqual(reference.tobytes(), actual.tobytes())
        self.assertEqual(source.tobytes(), before)
        composite.assert_not_called()

    def test_exif_is_applied_once_and_already_aligned_rgb_is_not_copied(self):
        image = Image.linear_gradient("L").resize((320, 160)).convert("RGB")
        self.assertIs(prepare_jtp3_image(image), image)
        image.getexif()[274] = 6
        expected = ImageOps.exif_transpose(image)
        actual = prepare_jtp3_image(image)
        self.assertEqual(actual.size, (160, 320))
        self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(image.getexif()[274], 6)


if __name__ == "__main__":
    unittest.main()
