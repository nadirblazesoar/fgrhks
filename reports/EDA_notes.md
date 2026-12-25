# EDA notes

Panel: 792 A-share stocks, 2016-01-04 to 2025-12-31,
2430 trading days, 1,608,793 stock-day return observations.
Prices are back-adjusted (hfq). The first 5 trading days of each stock are
dropped so that IPO limit moves do not dominate the tails. All figures use English
labels, Times, 400 dpi and vector PDF output, 6.6 in wide.

**Fig 1 — Sample and market trend.** The investable universe grows from
476 to 790 stocks, so every cross-sectional statistic must be
computed on the stocks actually available on that date.

**Fig 2 — Return distribution.** Pooled skewness 0.62, excess kurtosis
6; the QQ plot leaves the normal line beyond roughly $|z|=3$.
Loss functions must be robust, and returns should be winsorised cross-sectionally
before use.

**Fig 3 — Volatility.** Rolling market volatility shows pronounced clustering and
regime shifts; cross-sectional dispersion averages 216 bp and varies
substantially across years.

**Fig 4 — Autocorrelation.** Returns are essentially white noise beyond the first
lag, whereas absolute returns stay strongly autocorrelated out to 20 days: the
predictable part is the magnitude of returns, not their direction. This is the
empirical basis for duration-type (persistence) factors.

**Fig 5 — Common factor.** The first principal component explains
25% of cross-sectional variance on average and the mean pairwise
correlation is 0.22. Labels must be cross-sectionally transformed,
otherwise the model spends capacity on market direction.

**Fig 6 — Stock-level indicators.** Median annualised volatility
40%, median Sharpe 0.41, median
maximum drawdown -62%.

**Data caveats.** (i) Back-adjusted prices are degenerate for 1 stock(s)
(sh600595): the series collapses towards zero in 2019,
producing spurious returns above +600%. These stocks are excluded; for the rest,
returns are masked whenever either leg is non-positive. (ii) All 792 stocks trade to the end of the sample, so the
panel is survivorship-biased and out-of-sample results are an upper bound.
