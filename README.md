# Photo 语言与引擎

Photo 是面向栅格图像的表达式语言。解释器在 NumPy 上按行块执行像素公式。命令行、Python 和 Photo Agent 共享同一个算子注册表。安装命令为 `python -m pip install .`，在本仓库根目录执行即可。使用自然语言修图的终端工具见 [Photo Agent](https://github.com/nannaje7-commits/photo-agent)。

```bash
photo check examples/dodge.photo
photo run examples/dodge.photo -i portrait.png -o portrait-lit.png
photo inspect portrait-lit.png
photo ops
```

## 写一个像素程序

这个例子从水平方向相邻像素的亮度差生成浮雕，沿用输入的透明度。

```text
fn relief(c) = 0.5 + (at(-1,0,c) - at(1,0,c)) * 1.8
export pixels(input, relief("r"), relief("g"), relief("b"))
```

`let` 绑定不可重复定义的名字。`fn` 定义表达式函数，可引用定义时已有的变量和函数。单条 `export` 给出最终图像，放在程序末尾。语句可用换行或分号隔开，括号和列表内允许换行。`#` 开始行注释。参数按位置传递，字符串使用双引号。

| 元素 | 行为 |
| --- | --- |
| `r g b a` | 当前像素的浮点通道，范围 0 到 1 |
| `x y`、`u v`、`w h` | 像素坐标、归一化坐标和图像宽高。左上角为原点 |
| `pixels(im,red,green,blue[,alpha])` | 逐通道计算新图。省略 alpha 时沿用输入 alpha |
| `at(dx,dy,"r")` | 在当前图像中读取相对位置。默认使用最近邻和边缘钳制 |
| `sample(im,x,y,"l")` | 按绝对坐标采样。RGBA 图像通道可选 `r g b a l`，其中 `l` 表示亮度 |
| `plane(source,expr)`、`plane(w,h,expr)` | 生成有符号 float32 单通道平面，可保存负数和大于 1 的中间值。已有平面的当前值用 `p` 读取 |
| `reduce(field,"mean")` | 对整张平面计算 `min`、`max`、`sum` 或 `mean`。求和与均值用 float64 累加 |
| `where(test,yes,no)`、`mix(a,b,t)` | 按像素选择或插值 |
| `iterate(seed,count,step)` | 反复执行 `fn step(state,index)`，返回最终状态。序号从零开始，最多 1024 次 |
| `asset("name")` | 获取宿主通过 `--asset name=文件` 绑定的图片 |
| `+ - * / % ^`、`&& || !` | 四则运算、取余、幂、逻辑组合，也支持比较运算符 |

输入可省略。程序可以用 `solid` 创建自己的画布。以下代码生成一张有透明通道的渐变图。

```text
let canvas = solid(640, 360, 0, 0, 0)
export pixels(canvas, u, v, 0.32, smoothstep(0,0.1,u))
```

## 局部修改、卷积与合成

```text
let selection = ellipse(input, width(input)*0.5, height(input)*0.4, 80, 56, 14)
let sharpened = convolve(input, [[0,-1,0],[-1,5,-1],[0,-1,0]])
export blend(input, sharpened, "normal", 0.7, selection)
```

支持颜色选区、矩形和椭圆羽化蒙版、曲线、卷积核、曝光、对比度、饱和度、模糊、裁剪、缩放、旋转、翻转和多图合成。`mask` 修改透明度。`tint` 在蒙版内混入颜色。`paste` 将另一张图放在指定坐标。`blend` 按 source-over 处理半透明图层，支持 normal、multiply、screen、overlay、difference、darken 和 lighten。

```text
let stamp = asset("stamp")
export paste(input, stamp, width(input)-width(stamp)-16, 16, 0.8)
```

```bash
photo run stamp.photo -i travel.jpg --asset stamp=logo.png -o postcard.png
```

## 添加算子

用 `op` 将算法定义为公开的 Photo 算子。它可以调用内置函数、已加载的宿主算子和其他 `op`。图像和可变参数通过形参传入。函数体支持多个局部 `let`，用 `return` 返回图像、平面或数值。紧邻声明的上一行 `#` 注释会出现在算子目录里。`fn` 也支持这种多行函数体，适合当前程序私用的函数。

```text
# 在红通道显示水平亮度坡度，水平区域显示为中灰。
op slope(im, gain) {
    let lum = plane(im, 0.2126*r + 0.7152*g + 0.0722*b)
    let delta = plane(lum, (at(1,0) - at(-1,0)) * 0.5)
    return pixels(im, 0.5 + gain*sample(delta,x,y), g, b)
}
export slope(input, 2)
```

`at` 和 `sample` 最后两个可选参数为插值方式与边界方式。例如 `sample(field,x+0.5,y,"p","linear","wrap")` 在半像素位置做双线性插值并环绕读边界。插值支持 `nearest` 和 `linear`，边界支持 `clamp`、`wrap`、`mirror` 和 `zero`。平面默认通道为 `p`。把整图归约绑定在像素表达式外，供各行块共享。

法线贴图示例计算两个方向的有符号梯度，再将单位法线编码到 RGB。文件既可以直接渲染，也可以作为库加载。库可以只写 `op`，也可以从已有编辑脚本导入其中的公开声明。导入阶段只登记声明。一个程序内算子名唯一，当前程序的同名定义可以替换导入的版本。[完整法线贴图程序](examples/normal-map.photo)

```bash
photo check examples/normal-map.photo
photo run examples/normal-map.photo -i height.png -o normal.png
photo ops --json --lib examples/normal-map.photo
```

其他脚本只需写 `export normal_map(input, 3)`，运行时传入同一个 `--lib`。一条命令可以传入多个库。`photo check` 在渲染前检查语法、名字作用域和已知签名的参数数量，并返回行列位置。实际的图像尺寸和像素值在执行时检查。

### 宿主插件

可以用 Photo 写函数和迭代，也可以用 Python 注册新的数组运算、编解码器或模型调用。插件导出 `register(engine)`，使用 `engine.register(name, callable, signature, description)`。签名和描述会同时出现在 `photo ops` 和 Agent 的模型上下文中。

```python
from photo_lang import Raster

def register(engine):
    def swap_rb(im):
        return Raster(im.data[:, :, [2, 1, 0, 3]])

    engine.register("swap_rb", swap_rb, "swap_rb(im)", "Exchange red and blue channels.")
```

```bash
photo ops --plugin examples/duotone.py
photo run style.photo -i face.png -o duo.png --plugin examples/duotone.py
```

上例的 `style.photo` 内容为 `export duotone(input)`。插件是由宿主显式加载的 Python 模块，拥有当前进程的权限。Photo 源码通过自己的解析器和解释器运行，素材由宿主绑定。

## PhotoCraft

CLI 和 Agent 会发现虚拟环境或 PATH 中的 `photocraft-cli`，也可以通过 `--photocraft` 或 `PHOTOCRAFT_CLI` 指定可执行文件。脚本可直接调用 `craft_sharpen` 和 `craft_curves`。桥接通过临时 PNG 将工作图送进 PhotoCraft，再读取其实际输出。曲线控制点采用 PhotoCraft 的 0 到 255 刻度。

```text
export craft_curves(input, [[0,0],[128,165],[255,255]])
```

```bash
photo run grade.photo -i input.png -o result.png --photocraft /path/to/photocraft-cli
```

## 数据格式

工作缓冲区是只读的 `H × W × 4` float32 RGBA 数组。每个产生栅格的算子将通道限制在 0 到 1。缩放和模糊在预乘 alpha 下执行，以减少透明边缘的杂色。导入时应用 EXIF 方向，使用 Pillow 转为 8 位 RGBA。文件输出支持 PNG、JPEG、无损 WebP 和 TIFF，JPEG 使用白色衬底。照片的 ICC、EXIF 和 PSD 图层元数据不随栅格导出。默认单张栅格上限为 3200 万像素，`PHOTO_MAX_PIXELS` 可以按可用内存调整。

```python
from photo_lang import Engine, Raster

engine = Engine()
result = engine.render("export grayscale(input)", Raster.open("in.png"))
result.save("out.png")
```
