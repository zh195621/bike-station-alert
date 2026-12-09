# 四城实时库存接入

需要 Python 3.11 或更新版本。解压后打开终端，在解压目录运行以下命令。

    python backend/live_snapshot.py --watch

四城每轮相隔约两分钟刷新。只更新巴黎可用以下命令。

    python backend/live_snapshot.py velib --watch

按 Ctrl+C 停止。网站运行在哪台电脑或服务器，就在那里跑脚本，使网站后端能读取同一目录的 JSON。

| 城市 | 文件 |
|---|---|
| 巴塞罗那 | backend/data/live/bicing.json |
| 巴黎都市区 | backend/data/live/velib.json |
| 瓦伦西亚 | backend/data/live/valenbisi.json |
| 卢布尔雅那 | backend/data/live/bicikelj.json |

由现有网站后端把选中城市的文件返回给地图，例如通过 /api/live/velib。前端按 network_tag 和 station_id 匹配站点，用 available_bikes 显示可借数。每行还有经纬度、status、ts 和 observed_at。ts 是脚本取得快照的时间，observed_at 是站点观测时间，二者用 UTC。

请求失败时，脚本保留上一版文件。页面据当前时间和 observed_at 判断数据是否过期，超过五分钟可标为数据较旧。状态为 paused 或 unknown 时，把可借数显示为空白或对应状态。examples/velib-snapshot.json 是一次实测的固定样例，可用于检查字段格式。

在地图上注明数据来源 [CityBikes](https://citybik.es/)。项目数据接口详见 [CityBikes v2 文档](https://docs.citybik.es/api/v2)。
