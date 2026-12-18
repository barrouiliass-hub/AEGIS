"""Early graphics compatibility probe. No application modules required."""
import json
from pathlib import Path
from panda3d.core import loadPrcFileData, PNMImage, CardMaker, StringStream
loadPrcFileData('', 'win-size 1280 720\naudio-library-name null\nsync-video false\nmodel-cache-models false\nmodel-cache-textures false\n')
from direct.showbase.ShowBase import ShowBase

app = ShowBase(windowType='offscreen')
if not app.win:
    raise RuntimeError('No graphics output available')
app.setBackgroundColor(.025, .04, .06)
app.camera.setPos(0, -10, 2)
card = CardMaker('probe geometry')
card.setFrame(-1, 1, -1, 1)
model = app.render.attachNewNode(card.generate())
model.setColor(.2, .8, .6, 1)
model.setHpr(35, 20, 0)
app.camera.lookAt(model)
for _ in range(8):
    app.graphicsEngine.renderFrame()
gsg = app.win.getGsg()
Path('output').mkdir(exist_ok=True)
image = PNMImage()
assert app.win.getScreenshot(image)
stream = StringStream()
assert image.write(stream, 'probe.png')
Path('output/graphics_probe.png').write_bytes(stream.getData())
result = {'vendor': gsg.getDriverVendor(), 'renderer': gsg.getDriverRenderer(), 'version': gsg.getDriverVersion(), 'size': [app.win.getXSize(), app.win.getYSize()]}
Path('output/graphics_probe.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result))
app.destroy()
