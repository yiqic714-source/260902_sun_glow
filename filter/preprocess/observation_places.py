"""Detect explicit observation places inconsistent with the posting location."""
import re
import unicodedata

# Curated administrative names for the geographic levels compared here.
PROVINCES = {
    "北京": "北京", "天津": "天津", "上海": "上海", "重庆": "重庆",
    "河北": "石家庄 唐山 秦皇岛 邯郸 邢台 保定 张家口 承德 沧州 廊坊 衡水 三河",
    "山西": "太原 大同 阳泉 长治 晋城 朔州 晋中 运城 忻州 临汾 吕梁 介休",
    "内蒙古": "呼和浩特 包头 乌海 赤峰 通辽 鄂尔多斯 呼伦贝尔 巴彦淖尔 乌兰察布 兴安 锡林郭勒 阿拉善 满洲里",
    "辽宁": "沈阳 大连 鞍山 抚顺 本溪 丹东 锦州 营口 阜新 辽阳 盘锦 铁岭 朝阳 葫芦岛",
    "吉林": "长春 吉林市 四平 辽源 通化 白山 松原 白城 延边 吉林 延吉",
    "黑龙江": "哈尔滨 齐齐哈尔 鸡西 鹤岗 双鸭山 大庆 伊春 佳木斯 七台河 牡丹江 黑河 绥化 大兴安岭 漠河",
    "江苏": "南京 无锡 徐州 常州 苏州 南通 连云港 淮安 盐城 扬州 镇江 泰州 宿迁",
    "浙江": "杭州 宁波 温州 嘉兴 湖州 绍兴 金华 衢州 舟山 台州 丽水",
    "安徽": "合肥 芜湖 蚌埠 淮南 马鞍山 淮北 铜陵 安庆 黄山 滁州 阜阳 宿州 六安 亳州 池州 宣城",
    "福建": "福州 厦门 莆田 三明 泉州 漳州 南平 龙岩 宁德",
    "江西": "南昌 景德镇 萍乡 九江 新余 鹰潭 赣州 吉安 宜春 抚州 上饶",
    "山东": "济南 青岛 淄博 枣庄 东营 烟台 潍坊 济宁 泰安 威海 日照 临沂 德州 聊城 滨州 菏泽",
    "河南": "郑州 开封 洛阳 平顶山 安阳 鹤壁 新乡 焦作 濮阳 许昌 漯河 三门峡 南阳 商丘 信阳 周口 驻马店 济源",
    "湖北": "武汉 黄石 十堰 宜昌 襄阳 鄂州 荆门 孝感 荆州 黄冈 咸宁 随州 恩施 仙桃 潜江 天门 神农架 襄樊",
    "湖南": "长沙 株洲 湘潭 衡阳 邵阳 岳阳 常德 张家界 益阳 郴州 永州 怀化 娄底 湘西",
    "广东": "广州 韶关 深圳 珠海 汕头 佛山 江门 湛江 茂名 肇庆 惠州 梅州 汕尾 河源 阳江 清远 东莞 中山 潮州 揭阳 云浮",
    "广西": "南宁 柳州 桂林 梧州 北海 防城港 钦州 贵港 玉林 百色 贺州 河池 来宾 崇左",
    "海南": "海口 三亚 三沙 儋州 五指山 琼海 文昌 万宁 东方 定安 屯昌 澄迈 临高 白沙 昌江 乐东 陵水 保亭 琼中",
    "四川": "成都 自贡 攀枝花 泸州 德阳 绵阳 广元 遂宁 内江 乐山 南充 眉山 宜宾 广安 达州 雅安 巴中 资阳 阿坝 甘孜 凉山",
    "贵州": "贵阳 六盘水 遵义 安顺 毕节 铜仁 黔西南 黔东南 黔南",
    "云南": "昆明 曲靖 玉溪 保山 昭通 丽江 普洱 临沧 楚雄 红河 文山 西双版纳 大理 德宏 怒江 迪庆",
    "西藏": "拉萨 日喀则 昌都 林芝 山南 那曲 阿里",
    "陕西": "西安 铜川 宝鸡 咸阳 渭南 延安 汉中 榆林 安康 商洛",
    "甘肃": "兰州 嘉峪关 金昌 白银 天水 武威 张掖 平凉 酒泉 庆阳 定西 陇南 临夏 甘南",
    "青海": "西宁 海东 海北 黄南 海南州 果洛 玉树 海西",
    "宁夏": "银川 石嘴山 吴忠 固原 中卫",
    "新疆": "乌鲁木齐 克拉玛依 吐鲁番 哈密 昌吉 博尔塔拉 巴音郭楞 阿克苏 克孜勒苏 喀什 和田 伊犁 塔城 阿勒泰 石河子 阿拉尔 图木舒克 五家渠 北屯 铁门关 双河 可克达拉 昆玉 胡杨河 新星 白杨",
    "香港": "香港", "澳门": "澳门",
    "台湾": "台北 新北 桃园 台中 台南 高雄 基隆 新竹 嘉义 苗栗 彰化 南投 云林 屏东 宜兰 花莲 台东 澎湖 金门 连江",
}
# County-level names used as posting or observation cities.
LOCAL_CITIES = {
    "义乌":"金华","东阳":"金华","永康":"金华","慈溪":"宁波","余姚":"宁波","慈溪市":"宁波",
    "常熟":"苏州","张家港":"苏州","昆山":"苏州","太仓":"苏州","吴江":"苏州","江阴":"无锡",
    "宜兴":"无锡","溧阳":"常州","海宁":"嘉兴","桐乡":"嘉兴","诸暨":"绍兴","乐清":"温州",
    "温岭":"台州","临海":"台州","晋江":"泉州","石狮":"泉州","胶州":"青岛","即墨":"青岛",
    "曲阜":"济宁","滕州":"枣庄","寿光":"潍坊","荣成":"威海","福清":"福州","武夷山":"南平",
    "新郑":"郑州","巩义":"郑州","林州":"安阳","长葛":"许昌","浏阳":"长沙","宁乡":"长沙",
    "普宁":"揭阳","廉江":"湛江","台山":"江门","英德":"清远","信宜":"茂名","景洪":"西双版纳",
    "腾冲":"保山","香格里拉":"迪庆","大理市":"大理","蒙自":"红河","芒市":"德宏","瑞丽":"德宏",
    "康定":"甘孜","西昌":"凉山","都江堰":"成都","简阳":"成都","敦煌":"酒泉","伊宁市":"伊犁",
    "伊宁":"伊犁","漠河":"大兴安岭","满洲里":"呼伦贝尔","延吉":"延边","库尔勒":"巴音郭楞","庐山":"九江","青城山":"成都","涠洲岛":"北海",
    "泸沽湖":None, # Across the Sichuan-Yunnan border.
    "成都新津":"成都","呼和浩特市":"呼和浩特","乌市":"乌鲁木齐",
}
AMBIGUOUS_CITY_TERMS = {"朝阳", "东方", "新星", "白杨", "中山", "嘉义", "连江", "长安", "海南州"}
PROVINCE_ALIASES = {
    "廣東":"广东","廣西":"广西","臺灣":"台湾","台灣":"台湾","中國臺灣":"台湾","中国台湾":"台湾",
    "澳門":"澳门","黑龍江":"黑龙江","內蒙古":"内蒙古","陝西":"陕西","陜西":"陕西","瀋陽":"沈阳",
    "蘇州":"苏州","廣州":"广州","廈門":"厦门","香港特区":"香港","香港特别行政区":"香港",
}
FOREIGN = {
    "日本","韩国","美国","英国","法国","俄罗斯","澳大利亚","新西兰","加拿大","越南",
    "老挝","缅甸","马来西亚","新加坡","印度尼西亚","印尼","菲律宾","柬埔寨","泰国",
    "德国","意大利","西班牙","葡萄牙","土耳其","瑞士","奥地利","冰岛","挪威","瑞典",
    "马尔代夫","尼泊尔","蒙古国","东京","大阪","京都","首尔","曼谷","普吉岛","巴厘岛",
    "吉隆坡","悉尼","墨尔本","纽约","旧金山","洛杉矶","伦敦","巴黎","温哥华",
}


def strip_posting_address(body, publishing):
    """Remove the rightmost confirmed platform address marker and its suffix."""
    location = publishing.strip()
    if not location:
        return body
    # Match the published location verbatim before inspecting the marker.
    pattern = re.escape(location)
    ending = re.search(r"(?<![0-9０-９])2\s*" + pattern + r"\s*(?:[（(]商圈[）)])?\s*(?:收起\s*d)?\s*$", body)
    if ending:
        return body[:ending.start()].rstrip()

    # Some older crawls spell out an administrative area or use a POI alias
    # in the footer. Only treat it as a footer if it has the platform's
    # city·POI shape with a matching leading city.
    markers = list(re.finditer(
        r"(?=(?:^|\s|(?<=#))2(?P<head>[^·・•‧\s2]{2,18})[·・•‧][^\n#]{1,100}\s*$)", body
    ))
    marker = markers[-1] if markers else None
    if marker:
        prefix = re.split(r"[·・•‧]", location, maxsplit=1)[0]
        def shorten(head):
            return re.sub(r"(?:藏族羌族|回族|藏族|蒙古族)?自治州$|(?:地区|市)$", "", head)
        if shorten(marker["head"]) == shorten(prefix):
            return body[:marker.start()].rstrip()
    return body


def region_key(publishing, cities):
    head = re.split(r"[·・•‧,，/|｜]", unicodedata.normalize("NFKC", publishing).strip(), maxsplit=1)
    if head[0] in {"中国", "中国大陆", "中华人民共和国"} and len(head) > 1:
        return region_key(head[1], cities)
    name = head[0].strip()
    name = PROVINCE_ALIASES.get(name, name)
    if name == "吉林市":
        return "吉林", "吉林市"
    name = re.sub(r"(?:壮族自治区|回族自治区|维吾尔自治区|自治区|省|市)$", "", name)
    if name in PROVINCES:
        return name, name if name in {"北京","天津","上海","重庆","香港","澳门"} else None
    city = LOCAL_CITIES.get(name, name)
    return (cities[city], city) if city in cities else None


def build_place_checker():
    cities = {city: province for province, values in PROVINCES.items() for city in values.split()}
    names = (set(cities) | set(PROVINCES) | set(LOCAL_CITIES) | set(PROVINCE_ALIASES) | FOREIGN) - AMBIGUOUS_CITY_TERMS
    words = "|".join(map(re.escape, sorted(names, key=lambda word: (-len(word), word))))
    place = rf"(?P<place>{words})(?:市|省)?"
    attachment = rf"{place}(?:(?:的)?(?:今天|今日|今晚|昨天|昨晚|昨日|前天)的?|的)?(?:壮美|最美|美丽|绝美|粉色|紫色|橘色|绚丽|世纪)?晚霞(?!湖|路|公园|街|站|行动|项目|乡|镇|社区|村)"
    report = r"(?:拍摄|拍到|拍下|看到|看见|目睹|遇到|遇见|欣赏到|观测到)"
    patterns = (
        ("地点直接修饰晚霞", re.compile(attachment)),
        ("在明确地点报告晚霞", re.compile(rf"在{place}[^，。！？；;#!\n]{{0,12}}?{report}[^，。！？；;#!\n]{{0,7}}?晚霞")),
        ("晚霞的拍摄地点", re.compile(rf"晚霞[^，。！？；;#!\n]{{0,12}}?(?:拍摄于|摄于){place}")),
    )
    hypothetical = re.compile(r"想去|希望|期待|打算|计划|如果|假如|向往|梦见|下次|未来|等我|想看")
    branding = re.compile(r"(?:农[业林]大学|理工大学|大学|学院|附中|电视台|航空|银行|队|卫视|校区|花园|小区|饭店|大厦)")
    comparison = re.compile(r"像|不及|不如|媲美|比不上|赛过|怀念|想念")
    non_report = re.compile(
        r"总(?:是|会)?出现在|常常出现在|(?:句|看|关于)晚霞的文案|歌词|诗词|以[^，。]{0,25}晚霞为灵感"
    )
    tag = re.compile(r"#[^#\n]{1,100}#")
    sight_evidence = re.compile(r"看到|看见|拍摄|拍到|拍下|实拍|摄于|图为|晚霞.{0,10}(?:太美|真美|好美|绚丽|壮观)")
    from functools import lru_cache
    lookup = lru_cache(maxsize=None)(lambda name: region_key(name, cities))

    def check(body, publishing):
        if "晚霞" not in body or non_report.search(body):
            return None
        posted = lookup(publishing)
        if posted is None:
            return None
        mentions = {}
        tags = list(tag.finditer(body))
        remaining = tag.sub("", body).strip()
        allow_tag = not remaining or bool(sight_evidence.search(remaining))

        for reason, pattern in patterns:
            for m in pattern.finditer(body):
                name = m["place"]
                if not allow_tag and any(t.start() < m.start() < t.end() for t in tags):
                    continue
                prefix = body[max(0, m.start()-9):m.start()]
                after = body[m.end():m.end()+12]
                if hypothetical.search(prefix) or comparison.search(prefix) or branding.search(after[:5]):
                    continue
                between = m.group()[m.end("place")-m.start():]
                if re.match(r"(?:市|省)?\s*(?:[-—–→↔]|飞往|到达|前往|途经)", between):
                    continue
                if re.search(r"机场|航班|航空|国际机场|路口|宾馆|酒店",after[:6]):
                    continue
                key = ("国外", name) if name in FOREIGN else lookup(name)
                if key is not None:
                    mentions.setdefault(key, (name, m.group(), reason))
        if not mentions:
            return None
        # A reference to the posting city's own sky can disambiguate an
        # outside photo quoted for comparison.
        if posted[1] and re.search(re.escape(posted[1]) + r"[^，。！；#]{1,8}的晚霞", remaining):
            return None
        # If two descriptions disagree, the row lacks a single clear location.
        provinces = {key[0] for key in mentions}
        named_cities = {key[1] for key in mentions if key[1]}
        if len(provinces) != 1 or len(named_cities) > 1:
            return None
        province, city = max(mentions, key=lambda key: bool(key[1]))
        if province == posted[0] and (not city or not posted[1] or city == posted[1]):
            return None
        # Cities on opposite sides of one administrative boundary can share the
        # same sky. Require an explicit city reference to count a same-province mismatch.
        return mentions[province, city]

    return check
