class NullAudio:
    """静音实现：无声卡或测试环境使用，接口与 Audio 相同"""
    def __getattr__(s, k): return lambda *a, **k: None
