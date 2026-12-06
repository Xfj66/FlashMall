import atexit
import json
import os
import tempfile
from typing import Any

from sqlalchemy import create_engine, event, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from src.core.config import Settings, get_settings
from src.db.models import Base, Coupon, Product

SEED_PRODUCTS: list[dict[str, Any]] = [
    # ---------------- 笔记本电脑 (laptop) ----------------
    {
        "sku": "FM-LAP-001",
        "title": "ThinkBook 14+ 2026 锐龙版 轻薄全能本 32G 1T 3K高刷屏",
        "brand": "联想",
        "category": "laptop",
        "price_cents": 529900,
        "stock": 40,
        "sales_count": 3280,
        "rating": 4.9,
        "specs": {"cpu": "R7-8845H", "ram": "32GB", "storage": "1TB SSD", "weight_kg": 1.48, "battery_hr": 14},
        "tags": "轻薄本 写代码 编程 开发 办公 长续航 金属机身 全接口 32G大内存",
        "description": "专为程序员与理工科学生打造的轻薄全能笔记本，32GB大内存轻松运行Docker与本地IDE，14小时长续航，自带RJ45网口与双USB4接口。",
    },
    {
        "sku": "FM-LAP-002",
        "title": "红米 RedmiBook Pro 14 2026 酷睿Ultra5 16G 1T 2.8K轻薄本",
        "brand": "小米",
        "category": "laptop",
        "price_cents": 389900,
        "stock": 55,
        "sales_count": 4620,
        "rating": 4.8,
        "specs": {"cpu": "Ultra5-125H", "ram": "16GB", "storage": "1TB SSD", "weight_kg": 1.46, "battery_hr": 16},
        "tags": "轻薄本 性价比 办公 写代码 大学 便携 长续航 高分屏",
        "description": "4000元内高性价比轻薄本，80Wh大电池带来16小时办公续航，适合日常Python编程、论文写作与通勤携带。",
    },
    {
        "sku": "FM-LAP-003",
        "title": "荣耀 MagicBook X14 2026 战斗版 16G 512G 学生轻薄办公本",
        "brand": "荣耀",
        "category": "laptop",
        "price_cents": 289900,
        "stock": 60,
        "sales_count": 5100,
        "rating": 4.7,
        "specs": {"cpu": "i5-13420H", "ram": "16GB", "storage": "512GB SSD", "weight_kg": 1.40, "battery_hr": 12},
        "tags": "轻薄本 3000以内 写代码 入门编程 护眼屏 性价比 学生党 续航强",
        "description": "3000元以内超高性价比轻薄本，1.4kg轻盈金属机身与12小时续航，德国莱茵护眼屏，流畅运行VSCode、PyCharm与办公套件。",
    },
    {
        "sku": "FM-LAP-004",
        "title": "苹果 MacBook Air 13 M3 16G 512G 午夜色 超长续航轻薄本",
        "brand": "苹果",
        "category": "laptop",
        "price_cents": 849900,
        "stock": 25,
        "sales_count": 6400,
        "rating": 4.95,
        "specs": {"cpu": "Apple M3", "ram": "16GB", "storage": "512GB SSD", "weight_kg": 1.24, "battery_hr": 18},
        "tags": "轻薄本 macOS 写代码 静音 无风扇 18小时超长续航 剪辑 设计",
        "description": "无风扇极致静音设计与18小时超长电池续航，1.24kg羽量级便携，Unix终端体验深受软件工程师与创意工作者青睐。",
    },
    {
        "sku": "FM-LAP-005",
        "title": "联想拯救者 Y7000P 2026 i7-14700HX RTX4060 16G 1T 电竞游戏本",
        "brand": "联想",
        "category": "laptop",
        "price_cents": 769900,
        "stock": 20,
        "sales_count": 2950,
        "rating": 4.9,
        "specs": {"cpu": "i7-14700HX", "gpu": "RTX4060 8G", "ram": "16GB", "storage": "1TB SSD", "weight_kg": 2.35, "battery_hr": 6},
        "tags": "游戏本 独显 深度学习 3A大作 渲染 高刷新率 散热强",
        "description": "满功耗RTX4060独立显卡配霜刃Pro散热系统，流畅畅玩3A大型游戏，同时支持本地CUDA深度学习微调与视频渲染。",
    },
    {
        "sku": "FM-LAP-006",
        "title": "机械革命 无界14X 锐龙R7 24G 1T 金属轻薄编程本",
        "brand": "机械革命",
        "category": "laptop",
        "price_cents": 349900,
        "stock": 35,
        "sales_count": 3890,
        "rating": 4.8,
        "specs": {"cpu": "R7-8845HS", "ram": "24GB", "storage": "1TB SSD", "weight_kg": 1.45, "battery_hr": 13},
        "tags": "轻薄本 写代码 编程 双内存插槽 性价比 续航强 3500价位",
        "description": "双内存插槽与双M.2硬盘位扩展性强，24GB起步内存与13小时长续航，3500元档程序员极客优选轻薄本。",
    },
    # ---------------- 智能手机 (phone) ----------------
    {
        "sku": "FM-PHN-001",
        "title": "小米 15 徕卡光学影像 骁龙8至尊版 16G+512G 小屏旗舰手机",
        "brand": "小米",
        "category": "phone",
        "price_cents": 449900,
        "stock": 80,
        "sales_count": 7200,
        "rating": 4.9,
        "specs": {"screen": "6.36寸直屏", "battery_mah": 5400, "charge_w": 90, "camera": "徕卡三摄"},
        "tags": "小屏旗舰 拍照 徕卡 续航 无线充电 5G手机 高性能",
        "description": "黄金手感6.36英寸直屏旗舰，5400mAh高密度电池兼顾轻薄与长续航，徕卡三摄带来出色人像与夜景拍摄体验。",
    },
    {
        "sku": "FM-PHN-002",
        "title": "红米 K80 骁龙8Gen3 2K护眼直屏 6550mAh大电池 12G+256G",
        "brand": "小米",
        "category": "phone",
        "price_cents": 239900,
        "stock": 120,
        "sales_count": 9800,
        "rating": 4.85,
        "specs": {"screen": "6.67寸2K直屏", "battery_mah": 6550, "charge_w": 90, "camera": "5000万光影猎人"},
        "tags": "性价比 游戏手机 超长续航 大电池 2K屏 2500以内 学生手机",
        "description": "6550mAh超大金沙江电池重度使用两天一充，2K全亮度DC调光护眼直屏与旗舰级性能，2500元内性能续航双料水桶机。",
    },
    {
        "sku": "FM-PHN-003",
        "title": "苹果 iPhone 16 Pro 256G 沙漠钛金属 A18 Pro 影像旗舰",
        "brand": "苹果",
        "category": "phone",
        "price_cents": 799900,
        "stock": 30,
        "sales_count": 8500,
        "rating": 4.95,
        "specs": {"screen": "6.3寸120Hz", "battery_mah": 3582, "charge_w": 30, "camera": "4800万潜望长焦"},
        "tags": "iOS 旗舰 拍视频 钛金属 4K120帧 苹果生态",
        "description": "A18 Pro芯片加持，支持4K 120fps杜比视界视频录制与5倍光学长焦，与MacBook和AirPods无缝生态协同。",
    },
    {
        "sku": "FM-PHN-004",
        "title": "一加 Ace 5 骁龙8Gen3 冰川电池6400mAh 16G+512G 电竞手机",
        "brand": "一加",
        "category": "phone",
        "price_cents": 269900,
        "stock": 75,
        "sales_count": 5300,
        "rating": 4.85,
        "specs": {"screen": "6.78寸1.5K直屏", "battery_mah": 6400, "charge_w": 80, "camera": "IMX906防抖"},
        "tags": "电竞 游戏手机 高帧率 16G大内存 续航强 性价比",
        "description": "风驰游戏内核实现主流手游原生120帧满帧稳跑，6400mAh冰川电池与16G+512G大存储一步到位。",
    },
    {
        "sku": "FM-PHN-005",
        "title": "华为 Mate 70 12G+512G 鸿蒙生态 红枫原色影像 卫星消息手机",
        "brand": "华为",
        "category": "phone",
        "price_cents": 569900,
        "stock": 45,
        "sales_count": 6100,
        "rating": 4.9,
        "specs": {"screen": "6.7寸昆仑玻璃", "battery_mah": 5300, "charge_w": 66, "camera": "红枫原色四摄"},
        "tags": "鸿蒙 商务旗舰 拍照 昆仑玻璃 耐摔 信号强 卫星通信",
        "description": "第二代昆仑玻璃大幅提升抗摔能力，红枫原色影像精准还原色彩，灵犀通信确保地铁地库信号稳定。",
    },
    # ---------------- 耳机音频 (audio) ----------------
    {
        "sku": "FM-AUD-001",
        "title": "索尼 WH-1000XM5 头戴式主动降噪无线蓝牙耳机 铂金银",
        "brand": "索尼",
        "category": "audio",
        "price_cents": 199900,
        "stock": 50,
        "sales_count": 4100,
        "rating": 4.9,
        "specs": {"type": "头戴式", "anc_db": 48, "battery_hr": 30, "codec": "LDAC"},
        "tags": "降噪耳机 头戴式 图书馆 地铁 通勤 沉浸学习 高音质 长续航",
        "description": "双芯驱动8麦克风旗舰级主动降噪，精准过滤地铁轰鸣与图书馆人声杂音，支持LDAC无损传输与30小时续航。",
    },
    {
        "sku": "FM-AUD-002",
        "title": "苹果 AirPods Pro 2 (USB-C) 主动降噪入耳式无线耳机",
        "brand": "苹果",
        "category": "audio",
        "price_cents": 159900,
        "stock": 90,
        "sales_count": 11200,
        "rating": 4.95,
        "specs": {"type": "入耳式", "anc_db": 46, "battery_hr": 30, "codec": "AAC"},
        "tags": "降噪耳机 入耳式 苹果生态 自适应通透 便携 空间音频",
        "description": "H2芯片带来两倍主动降噪与自然通透模式，在iPhone、iPad和Mac之间毫秒级无缝切换，通话清晰。",
    },
    {
        "sku": "FM-AUD-003",
        "title": "漫步者 W820NB 双金标版 头戴式主动降噪蓝牙耳机",
        "brand": "漫步者",
        "category": "audio",
        "price_cents": 29900,
        "stock": 150,
        "sales_count": 14500,
        "rating": 4.8,
        "specs": {"type": "头戴式", "anc_db": 43, "battery_hr": 50, "codec": "LDAC"},
        "tags": "降噪耳机 头戴式 300以内 性价比 学生党 图书馆 自习 长续航",
        "description": "300元档双金标认证头戴降噪耳机，43dB深度降噪与50小时超长续航，零压感耳罩适合眼镜党长时间自习佩戴。",
    },
    {
        "sku": "FM-AUD-004",
        "title": "红米 Redmi Buds 6 Pro 圈瓷同轴三单元 55dB深度降噪真无线耳机",
        "brand": "小米",
        "category": "audio",
        "price_cents": 36900,
        "stock": 130,
        "sales_count": 8700,
        "rating": 4.85,
        "specs": {"type": "入耳式", "anc_db": 55, "battery_hr": 36, "codec": "LDAC"},
        "tags": "降噪耳机 入耳式 500以内 性价比 通勤 运动 蓝牙耳机",
        "description": "55dB旗舰级深度降噪覆盖宽频人声，圈瓷同轴三单元高解析音质，支持双设备连接与36小时综合续航。",
    },
    {
        "sku": "FM-AUD-005",
        "title": "韶音 OpenRun Pro 2 骨传导运动跑步开放式蓝牙耳机",
        "brand": "韶音",
        "category": "audio",
        "price_cents": 119800,
        "stock": 40,
        "sales_count": 3300,
        "rating": 4.9,
        "specs": {"type": "开放式骨传导", "anc_db": 0, "battery_hr": 12, "waterproof": "IP55"},
        "tags": "运动耳机 跑步 骑行 不入耳 骨传导 防水 防汗",
        "description": "骨气双单元开放式声学技术，跑步骑行不堵耳更安全，钛合金骨架狂甩不掉，IP55级防汗防水。",
    },
    # ---------------- 键盘外设 (keyboard) ----------------
    {
        "sku": "FM-KBD-001",
        "title": "Keychron K2 Pro 客制化三模无线机械键盘 静音茶轴 支持Mac/Win",
        "brand": "Keychron",
        "category": "keyboard",
        "price_cents": 49900,
        "stock": 70,
        "sales_count": 5600,
        "rating": 4.9,
        "specs": {"layout": "75% 84键", "switch": "静音茶轴", "mode": "蓝牙/2.4G/有线", "qmk_via": True},
        "tags": "机械键盘 写代码 程序员 静音 办公室 宿舍 无线三模 Mac适配",
        "description": "原生支持QMK/VIA开源改键与Mac/Windows一键切换，静音茶轴手感柔和不扰邻，适合工位写代码与宿舍夜间使用。",
    },
    {
        "sku": "FM-KBD-002",
        "title": "VGN S99 客制化Gasket结构三模机械键盘 阿尼亚线性轴 98配列",
        "brand": "VGN",
        "category": "keyboard",
        "price_cents": 32900,
        "stock": 95,
        "sales_count": 8200,
        "rating": 4.85,
        "specs": {"layout": "98配列带数字区", "switch": "阿尼亚轴", "mode": "三模无线", "battery_mah": 6000},
        "tags": "机械键盘 麻将音 性价比 办公 游戏 带小键盘 无线三模",
        "description": "带独立数字小键盘的98配列，五层消音填充带来温润HIFI麻将音，6000mAh大电池无线办公游戏两相宜。",
    },
    {
        "sku": "FM-KBD-003",
        "title": "罗技 MX Keys S 无线蓝牙智能背光薄膜办公键盘 多设备切换",
        "brand": "罗技",
        "category": "keyboard",
        "price_cents": 69900,
        "stock": 60,
        "sales_count": 4900,
        "rating": 4.9,
        "specs": {"layout": "全尺寸108键", "switch": "剪刀脚超静音", "mode": "蓝牙/Logi Bolt", "multi_host": 3},
        "tags": "静音键盘 办公 写代码 剪刀脚 多设备切换 极度安静 商务",
        "description": "剪刀脚球形凹面键帽打字几乎零噪音，支持一键在三台电脑/平板间无缝切换，手近感应智能白光背光。",
    },
    {
        "sku": "FM-KBD-004",
        "title": "狼蛛 F75 75配列无线三模机械键盘 冰脉静音轴 性价比客制化",
        "brand": "狼蛛",
        "category": "keyboard",
        "price_cents": 19900,
        "stock": 160,
        "sales_count": 19500,
        "rating": 4.8,
        "specs": {"layout": "75% 80键", "switch": "冰脉静音轴", "mode": "三模无线", "battery_mah": 4000},
        "tags": "机械键盘 200以内 性价比 静音 宿舍 学生党 无线三模 写代码",
        "description": "200元内现象级客制化无线机械键盘，搭载多媒体旋钮与全键热插拔静音轴体，宿舍熬夜敲代码不打扰室友。",
    },
    # ---------------- 显示器 (monitor) ----------------
    {
        "sku": "FM-MON-001",
        "title": "戴尔 U2723QE 27英寸 4K IPS Black 专业设计编程显示器 Type-C 90W反充",
        "brand": "戴尔",
        "category": "monitor",
        "price_cents": 329900,
        "stock": 25,
        "sales_count": 3100,
        "rating": 4.95,
        "specs": {"size_inch": 27, "resolution": "4K 3840x2160", "refresh_hz": 60, "type_c_w": 90},
        "tags": "4K显示器 写代码 护眼 专业色彩 Type-C一线连 90W反向充电 Mac绝配",
        "description": "IPS Black 2000:1高对比度4K超清屏，代码字体锐利清晰，内置Type-C 90W反向供电与KVM扩展坞，一根线连接笔记本。",
    },
    {
        "sku": "FM-MON-002",
        "title": "红米 Redmi A27U 27英寸 4K超清 IPS 办公编程护眼显示器 Type-C 65W",
        "brand": "小米",
        "category": "monitor",
        "price_cents": 139900,
        "stock": 65,
        "sales_count": 7800,
        "rating": 4.85,
        "specs": {"size_inch": 27, "resolution": "4K 3840x2160", "refresh_hz": 60, "type_c_w": 65},
        "tags": "4K显示器 1500以内 性价比 写代码 护眼 Type-C一线连 竖屏旋转",
        "description": "1500元以内超高性价比4K编程办公屏，出厂逐台校色Delta E<1，多功能支架支持90度竖屏旋转查看长代码与论文。",
    },
    {
        "sku": "FM-MON-003",
        "title": "HKC G27H2 27英寸 2K 180Hz Fast IPS 电竞游戏护眼显示器",
        "brand": "HKC",
        "category": "monitor",
        "price_cents": 89900,
        "stock": 85,
        "sales_count": 9200,
        "rating": 4.8,
        "specs": {"size_inch": 27, "resolution": "2K 2560x1440", "refresh_hz": 180, "type_c_w": 0},
        "tags": "2K显示器 高刷 180Hz 电竞 游戏 1000以内 性价比 宿舍外接屏",
        "description": "千元内2K 180Hz高刷新率Fast IPS屏，1ms极速响应无拖影，兼顾FPS竞技游戏与日常分屏写作业。",
    },
    {
        "sku": "FM-MON-004",
        "title": "LG 27UP850N 27英寸 4K HDR400 Type-C 96W反向充电 摄影剪辑显示器",
        "brand": "LG",
        "category": "monitor",
        "price_cents": 219900,
        "stock": 30,
        "sales_count": 3700,
        "rating": 4.9,
        "specs": {"size_inch": 27, "resolution": "4K 3840x2160", "refresh_hz": 60, "type_c_w": 96},
        "tags": "4K显示器 Type-C一线连 96W反充 剪辑 修图 写代码 内置音箱",
        "description": "95% DCI-P3广色域支持硬件校准，96W大功率Type-C一线连笔记本满血充电，自带双5W立体声音箱省去桌面连线。",
    },
    # ---------------- 充电与桌面配件 (accessory) ----------------
    {
        "sku": "FM-ACC-001",
        "title": "酷态科 15号电能柱 Ultra 20000mAh 210W大功率 笔记本快充充电宝",
        "brand": "酷态科",
        "category": "accessory",
        "price_cents": 32900,
        "stock": 110,
        "sales_count": 8600,
        "rating": 4.9,
        "specs": {"capacity_mah": 20000, "max_power_w": 210, "can_fly": True},
        "tags": "充电宝 移动电源 笔记本快充 可上飞机 出差 续航救星 数显",
        "description": "单口最高140W PD3.1双向快充，直接给MacBook和轻薄本满速续命，自带高清彩屏实时显示功率，符合民航登机标准。",
    },
    {
        "sku": "FM-ACC-002",
        "title": "安克 Anker 65W 氮化镓三口折叠便携快充头 手机笔记本通用",
        "brand": "安克",
        "category": "accessory",
        "price_cents": 12900,
        "stock": 200,
        "sales_count": 15400,
        "rating": 4.9,
        "specs": {"ports": "2C1A", "max_power_w": 65, "foldable": True},
        "tags": "氮化镓 充电器 快充头 便携 出差 凑单 笔记本手机通用",
        "description": "口红般小巧的65W三口氮化镓充电头，折叠插脚不刮包，出差带这一个即可同时给笔记本、手机与耳机供电。",
    },
    {
        "sku": "FM-ACC-003",
        "title": "绿联 十合一 Type-C 扩展坞 4K60Hz HDMI 千兆网口 100W PD供电",
        "brand": "绿联",
        "category": "accessory",
        "price_cents": 15900,
        "stock": 140,
        "sales_count": 12800,
        "rating": 4.85,
        "specs": {"ports": "10合1", "hdmi": "4K60Hz", "pd_w": 100, "rj45": True},
        "tags": "扩展坞 转接头 Type-C 轻薄本伴侣 外接显示器 网口 凑单",
        "description": "解决轻薄本与MacBook接口不足痛点，集千兆网口、4K60Hz HDMI、SD/TF读卡器与100W快充口于一体。",
    },
    {
        "sku": "FM-ACC-004",
        "title": "罗技 MX Master 3S 无线蓝牙静音办公鼠标 电磁滚轮 8000DPI",
        "brand": "罗技",
        "category": "accessory",
        "price_cents": 54900,
        "stock": 75,
        "sales_count": 9100,
        "rating": 4.95,
        "specs": {"dpi": 8000, "silent_click": True, "multi_host": 3},
        "tags": "办公鼠标 人体工学 静音 写代码 电磁滚轮 程序员神器 无线鼠标",
        "description": "MagSpeed电磁滚轮每秒千行极速浏览长代码与日志，静音微动点击安静，玻璃表面也能精准追踪。",
    },
    {
        "sku": "FM-ACC-005",
        "title": "雷蛇 毒蝰 V3 极速版 轻量无线电竞游戏鼠标 30K光学传感器",
        "brand": "雷蛇",
        "category": "accessory",
        "price_cents": 39900,
        "stock": 65,
        "sales_count": 5200,
        "rating": 4.85,
        "specs": {"dpi": 30000, "weight_g": 82, "mode": "2.4G低延迟"},
        "tags": "游戏鼠标 电竞 轻量化 低延迟 FPS 无线鼠标",
        "description": "职业电竞级30K光学传感器与HyperSpeed超低延迟无线连接，指握抓握皆舒适，精准拉枪不丢帧。",
    },
    {
        "sku": "FM-ACC-006",
        "title": "致态 TiPlus7100 2TB PCIe 4.0 M.2 固态硬盘 7000MB/s 长江存储颗粒",
        "brand": "致态",
        "category": "accessory",
        "price_cents": 89900,
        "stock": 50,
        "sales_count": 10400,
        "rating": 4.95,
        "specs": {"capacity": "2TB", "interface": "PCIe 4.0 NVMe", "read_mbs": 7000},
        "tags": "固态硬盘 SSD 2TB 扩容 笔记本升级 游戏加速 发热低",
        "description": "长江存储原厂晶栈Xtacking颗粒，单面PCB设计发热量极低，读取速度高达7000MB/s，轻薄本和游戏本扩容首选。",
    },
]

SEED_COUPONS: list[dict[str, Any]] = [
    {
        "code": "PLAT_300_30",
        "name": "平台满300减30券",
        "coupon_type": "FULL_REDUCE",
        "min_spend_cents": 30000,
        "discount_cents": 3000,
        "discount_rate": 1.0,
        "max_discount_cents": 0,
        "target_category": None,
        "stackable": True,
        "stack_group": "platform",
    },
    {
        "code": "PLAT_1000_120",
        "name": "平台大额满1000减120券",
        "coupon_type": "FULL_REDUCE",
        "min_spend_cents": 100000,
        "discount_cents": 12000,
        "discount_rate": 1.0,
        "max_discount_cents": 0,
        "target_category": None,
        "stackable": True,
        "stack_group": "platform",
    },
    {
        "code": "PLAT_3000_350",
        "name": "数码焕新满3000减350券",
        "coupon_type": "FULL_REDUCE",
        "min_spend_cents": 300000,
        "discount_cents": 35000,
        "discount_rate": 1.0,
        "max_discount_cents": 0,
        "target_category": None,
        "stackable": True,
        "stack_group": "platform",
    },
    {
        "code": "VIP_92_OFF",
        "name": "会员92折券（封顶减400，不可与其他券叠加）",
        "coupon_type": "PERCENT_OFF",
        "min_spend_cents": 50000,
        "discount_cents": 0,
        "discount_rate": 0.92,
        "max_discount_cents": 40000,
        "target_category": None,
        "stackable": False,
        "stack_group": "exclusive_vip",
    },
    {
        "code": "CAT_LAPTOP_200",
        "name": "笔记本品类满2500减200券（可与平台券叠加）",
        "coupon_type": "CATEGORY_REDUCE",
        "min_spend_cents": 250000,
        "discount_cents": 20000,
        "discount_rate": 1.0,
        "max_discount_cents": 0,
        "target_category": "laptop",
        "stackable": True,
        "stack_group": "category_laptop",
    },
    {
        "code": "CAT_ACC_30",
        "name": "外设配件满200减30券（可与平台券叠加）",
        "coupon_type": "CATEGORY_REDUCE",
        "min_spend_cents": 20000,
        "discount_cents": 3000,
        "discount_rate": 1.0,
        "max_discount_cents": 0,
        "target_category": "accessory",
        "stackable": True,
        "stack_group": "category_accessory",
    },
]


class DatabaseManager:
    """PostgreSQL 数据库管理器：支持 Docker PG 16 自动连接与 SQLite 内存平滑降级。"""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        prefer_sqlite_memory: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine, self.db_mode = self._init_engine(prefer_sqlite_memory=prefer_sqlite_memory)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )
        Base.metadata.create_all(self.engine)

    def _init_engine(self, *, prefer_sqlite_memory: bool) -> tuple[Engine, str]:
        if not prefer_sqlite_memory:
            try:
                pg_eng = create_engine(
                    self.settings.database_url,
                    pool_size=20,
                    max_overflow=30,
                    pool_pre_ping=True,
                    connect_args={"connect_timeout": 2},
                )
                with pg_eng.connect() as conn:
                    conn.execute(text("SELECT 1"))
                return pg_eng, "postgresql"
            except Exception:
                pass

        # SQLite 降级库：临时文件 + WAL + NullPool（每 Session 独立连接，真并发）。
        # 不用 :memory:+StaticPool —— 那会让全部线程共享单一 DBAPI 连接，并发游标互相
        # 覆盖（Invalid isoformat / 事务互相回滚），Relay 并发压测会直接崩溃。
        fd, self._sqlite_temp_path = tempfile.mkstemp(prefix="flashmall_", suffix=".db")
        os.close(fd)
        atexit.register(self._cleanup_sqlite_temp)
        sqlite_eng = create_engine(
            f"sqlite:///{self._sqlite_temp_path}",
            connect_args={"check_same_thread": False, "timeout": 10},
            poolclass=NullPool,
        )
        _install_sqlite_pragmas(sqlite_eng)
        return sqlite_eng, "sqlite_memory"

    def _cleanup_sqlite_temp(self) -> None:
        path = getattr(self, "_sqlite_temp_path", None)
        if not path:
            return
        for suffix in ("", "-wal", "-shm"):
            try:
                os.remove(path + suffix)
            except OSError:
                pass
        self._sqlite_temp_path = None

    def get_session(self) -> Session:
        return self.SessionLocal()

    def seed_catalog_and_coupons(self) -> tuple[int, int]:
        """幂等灌入 30 款商品与 6 张促销优惠券。"""
        with self.get_session() as session:
            existing_prod = session.scalar(select(Product.id).limit(1))
            if existing_prod is None:
                for p in SEED_PRODUCTS:
                    session.add(
                        Product(
                            sku=p["sku"],
                            title=p["title"],
                            brand=p["brand"],
                            category=p["category"],
                            price_cents=p["price_cents"],
                            stock=p["stock"],
                            sales_count=p["sales_count"],
                            rating=p["rating"],
                            specs_json=json.dumps(p["specs"], ensure_ascii=False),
                            tags=p["tags"],
                            description=p["description"],
                            is_active=True,
                        )
                    )

            existing_coupon = session.scalar(select(Coupon.id).limit(1))
            if existing_coupon is None:
                for c in SEED_COUPONS:
                    session.add(Coupon(**c))

            session.commit()
            return session.query(Product).count(), session.query(Coupon).count()


def _install_sqlite_pragmas(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _record):  # noqa: ANN001
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=10000")
        cur.close()