"""用手算例子核对独立复算器，测试不依赖原始评级数据。"""
import math
import unittest

from audit_within_industry_returns import annual_return, nw_mean


class ReturnsAuditTests(unittest.TestCase):
    def test_bartlett_hac_by_hand(self):
        # [1,2,3,4]均值2.5；残差平方和5，一阶交叉和1.25。
        # Bartlett一阶权重1/2，meat=5+2*(1/2)*1.25=6.25。
        # 未修正的标准误=sqrt(6.25)/4=.625，t=4。
        mean, se, t_value, p_value = nw_mean([1, 2, 3, 4], 1)
        self.assertAlmostEqual(mean, 2.5)
        self.assertAlmostEqual(se, 0.625)
        self.assertAlmostEqual(t_value, 4)
        self.assertAlmostEqual(p_value, math.erfc(4 / math.sqrt(2)))

    def test_annual_return_compounds_each_leg(self):
        # 四个季度，1.1*.9*1*1=.99，年收益-1%。
        self.assertAlmostEqual(annual_return([0.1, -0.1, 0, 0]), -0.01)
        # 仅一季涨10%按四季折算，结果1.1^4-1=.4641。
        self.assertAlmostEqual(annual_return([0.1]), 0.4641)

    def test_invalid_inputs_are_rejected(self):
        for values, lag in (([1], 0), ([1, 1], 0), ([1, 2], 2), ([1, math.nan], 0)):
            with self.assertRaises(ValueError):
                nw_mean(values, lag)
        for values in ([], [-1.1], [math.inf]):
            with self.assertRaises(ValueError):
                annual_return(values)


if __name__ == "__main__":
    unittest.main()
