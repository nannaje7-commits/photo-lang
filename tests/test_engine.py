import tempfile
import unittest
from pathlib import Path

import numpy as np

from photo_lang import Engine, PhotoError, Raster, parse
from photo_lang.extensions import configured_engine


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()

    def test_pixel_scope_across_tiles_and_immutable_source(self):
        base = self.engine.render("export pixels(solid(9,263,0,0,0,.5), u,v,0)")
        out = self.engine.render('fn next(c) = at(1,1,c)\nexport pixels(input,next("r"),next("g"),b)', base)
        np.testing.assert_allclose(out.data[127, 5], [6/8, 128/262, 0, .5])
        np.testing.assert_allclose(out.data[-1, -1], [1, 1, 0, .5])
        np.testing.assert_allclose(base.data[127, 5], [5/8, 127/262, 0, .5])

    def test_asset_sampling_kernel_and_functions(self):
        source = self.engine.render('export pixels(solid(3,1,0,0,0),u,0,0)')
        out = self.engine.render('fn sample_r(x) = sample(asset("ref"),x,0,"r")\n'
                                 'export pixels(input,sample_r(2-x),0,0)', source, {"ref": source})
        np.testing.assert_allclose(out.data[0, :, 0], [1, .5, 0])
        kernel = self.engine.render("export convolve(input,[[0,0,0],[1,0,0],[0,0,0]])", source)
        np.testing.assert_allclose(kernel.data[0, :, 0], [.5, 1, 1])

    def test_source_over_transparent_bottom_and_fractional_mask(self):
        out = self.engine.render('let b=solid(1,1,0,0,1,.5); let t=solid(1,1,1,0,0,.5); '
                                 'export blend(b,t,"normal",1,solid(1,1,.5,.5,.5))')
        np.testing.assert_allclose(out.data[0, 0], [.4, 0, .6, .625], atol=1e-6)
        out = self.engine.render('export blend(solid(1,1,0,0,1,0),solid(1,1,.8,.6,.1,.5),"multiply")')
        np.testing.assert_allclose(out.data[0, 0], [.8, .6, .1, .5], atol=1e-6)

    def test_geometry_interpolates_premultiplied_color(self):
        base = self.engine.render('export pixels(solid(2,1,0,0,0),1-u,0,u,u)')
        out = self.engine.render('export resize(input,12,3)', base)
        visible = out.data[:, :, 3] > 0
        np.testing.assert_allclose(out.data[:, :, 0][visible], 0)
        np.testing.assert_allclose(out.data[:, :, 2][visible], 1)
        self.assertEqual(self.engine.render("export rotate90(input)", base).size, (1, 2))

    def test_color_key_tint_and_iteration(self):
        out = self.engine.render("let im=pixels(solid(2,1,0,0,0,.35),u,1-u,0); "
                                 "let m=color_key(im,[1,0,0],.01); "
                                 "fn step(state,i)=tint(state,[0,0,1],.5,m); export iterate(im,2,step)")
        np.testing.assert_allclose(out.data[0], [[0,1,0,.35],[.25,0,.75,.35]], atol=1e-6)

    def test_static_diagnostics_and_numeric_errors(self):
        for source in ("let x=1", "export solid(1,1,0,0,0)\nlet y=2",
                       "export open(\"file\")", "export solid(200000,100000,0,0,0)",
                       "export pixels(solid(1,1,0,0,0),1/0,0,0)"):
            with self.subTest(source=source), self.assertRaisesRegex(PhotoError, r"\d+:\d+"):
                self.engine.render(source)
        self.assertEqual(len(parse("# heading\n\nlet x = 3\nexport solid(x,1,0,\n0,0)")), 2)

    def test_plugin_is_discoverable_and_codec_roundtrip(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "duotone.py"
        engine = configured_engine([str(path)])
        self.assertIn("duotone", engine.catalog())
        result = engine.render("export duotone(solid(3,4,0,0,0))")
        with tempfile.TemporaryDirectory() as directory:
            for suffix in ("png","tiff","webp","jpg"):
                dest = Path(directory, "out."+suffix)
                result.save(dest)
                reread = Raster.open(dest)
                self.assertEqual(reread.size, (3, 4))
                np.testing.assert_allclose(reread.data, result.data, atol=3/255)

    def test_signed_planes_and_reductions_across_tile_boundary(self):
        code = """
        let field = plane(3,130, x-1 + 2*(y==128))
        fn step(s,i) { let delta = i+1; return plane(s,p-delta) }
        let shifted = iterate(field,2,step)
        let lo = reduce(shifted,"min")
        let hi = reduce(shifted,"max")
        let avg = reduce(shifted,"mean")
        let accu = reduce(plane(3,1,where(x==0,1e8,where(x==1,1,-1e8))),"sum")
        let back = plane(shifted,at(0,1))
        export pixels(solid(width(field),height(field),0,0,0,.3),
            (sample(back,x,y)-lo)/(hi-lo), avg+3, accu)
        """
        out = self.engine.render(code)
        np.testing.assert_allclose(out.data[127,:,0], [.5,.75,1])
        np.testing.assert_allclose(out.data[128,:,0], [0,.25,.5])
        np.testing.assert_allclose(out.data[0,0,1:], [2/130,1,.3], atol=1e-6)

    def test_subpixel_sampling_and_edge_modes(self):
        for mode, expected in (("clamp",1), ("wrap",1.5), ("mirror",1.5), ("zero",.5)):
            with self.subTest(mode=mode):
                out = self.engine.render(f'let z=plane(2,2,1+x+2*y); '
                    f'let a=sample(z,-0.5,0,"p","linear","{mode}"); '
                    'let b=sample(z,.5,.5,"p","linear"); '
                    'let c=sample(plane(1,1,3),-10,20,"p","linear","mirror"); '
                    'export solid(1,1,a/4,b/4,c/4)')
                np.testing.assert_allclose(out.data[0,0,:3], [expected/4,2.5/4,.75])
        im = self.engine.render('export pixels(solid(3,1,0,0,0,.4),u,u,u)')
        out = self.engine.render('export pixels(input,at(.5,0,"r","linear","wrap"),g,b)', im)
        np.testing.assert_allclose(out.data[0,:,0], [.25,.75,.5])

    def test_public_photo_library_replay_replacement_and_scope(self):
        lib = '# Square the value\nop sq(v) { let y=v*v; return y }\nop twice(v)=sq(v)*2'
        extended = self.engine.with_library(lib)
        self.assertNotIn("sq", self.engine.catalog())
        self.assertEqual(extended.catalog()["sq"]["description"], "Square the value")
        prepared = extended.prepare("op sq(v)=v/2\nexport solid(1,1,twice(.4),0,0)")
        self.assertEqual(prepared.source.count("op sq("), 1)
        self.assertAlmostEqual(self.engine.render(prepared.source).data[0,0,0], .4)
        for script in ("let t=1; op hidden(v)=v+t; export input", "op stale(v)=missing(v); export input",
                       "op mask(v)=v; export input", "op a(v)=v; op a(v)=v+1; export input"):
            with self.subTest(script=script), self.assertRaisesRegex(PhotoError, r"\d+:\d+"):
                self.engine.prepare(script)
        for code in ("export plane(1,1,1)", "export plane(0,1,x)",
                     'export pixels(solid(1,1,0,0,0),reduce(plane(1,1,0),"min"),0,0)'):
            with self.subTest(code=code), self.assertRaises(PhotoError):
                self.engine.render(code)

    def test_normal_map_is_a_photo_operator_and_matches_analytic_slope(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "normal-map.photo"
        library = self.engine.with_library(example.read_text())
        self.assertIn("normal_map", library.catalog())
        self.assertNotIn("normal_map", self.engine.catalog())
        im = self.engine.render('export pixels(solid(3,1,0,0,0,.4),1-u,1-u,1-u)')
        out = library.render("export normal_map(input,2)", im)
        slope = np.array([-.5,-1,-.5])
        scale = 1/np.sqrt(1+slope*slope)
        np.testing.assert_allclose(out.data[0,:,0], .5-.5*slope*scale, atol=1e-6)
        np.testing.assert_allclose(out.data[0,:,1], .5)
        np.testing.assert_allclose(out.data[0,:,2], .5+.5*scale, atol=1e-6)
        np.testing.assert_allclose(out.data[0,:,3], .4)

    def test_check_reports_bad_calls_before_any_pixels_or_host_calls(self):
        calls = []
        self.engine.register("probe", lambda: calls.append(True), "probe()", "test probe")
        with self.assertRaisesRegex(PhotoError, r"2:8: resize expects 3 positional arguments, got 2"):
            self.engine.render("let side = probe()\nexport resize(input,4)")
        self.assertEqual(calls, [])
        with self.assertRaisesRegex(PhotoError, "unknown function 'typo'"):
            self.engine.prepare("fn local(im) { let c = typo(im); return c }; export local(input)")
        library = self.engine.with_library("op twice(x)=2*x\nexport external_only(input)")
        self.assertEqual(library.render("export solid(1,1,twice(.25),0,0)").data[0,0,0], .5)
