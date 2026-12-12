from photo_lang import Raster


def register(engine):
    def duotone(im):
        data = im.data.copy()
        light = (data[:, :, :3] @ [0.2126, 0.7152, 0.0722])[:, :, None]
        data[:, :, :3] = [0.035, 0.09, 0.20] + light * [0.93, 0.72, 0.36]
        return Raster(data)

    engine.register("duotone", duotone, "duotone(im)", "Map shadows to navy and highlights to amber.")
