# Feature distribution fits

ks = max gap between empirical and fitted CDF (< 0.05 good, < 0.15 ok, else poor). "tail" columns are the fit to everything above the minimum, reported when at least 5% of flows sit on the minimum.

## NF-UNSW-NB15-v3

{'numeric': 37, 'categorical': 11}

```
                    feature        kind  n_unique     min   median      p99      max  zero_frac    best_fit       ks fit_quality    runner_up tail_best_fit  tail_ks                                                       suggested
                L4_DST_PORT categorical     64617       0       80 6.36e+04 6.55e+04   0.000953                                                                                                                  embedding / one-hot
                   PROTOCOL categorical       255       0        6       17      255   2.54e-06                                                                                                                  embedding / one-hot
                   L7_PROTO categorical       141       0       36       92      421     0.0595                                                                                                                  embedding / one-hot
                   IN_BYTES     numeric     13658       1 1.58e+03 3.75e+04  2.7e+07          0       lomax   0.0962          ok  lognormal1p                                                                        log1p + z-score
                    IN_PKTS     numeric       892       1       16      356 2.02e+04          0     weibull    0.059          ok        lomax                                                        fitted CDF (or log1p + z-score)
                  OUT_BYTES     numeric     17833       0 2.46e+03 1.09e+06 1.47e+07     0.0274 lognormal1p    0.103          ok        lomax                                                                        log1p + z-score
                   OUT_PKTS     numeric      1227       0       18      746  1.1e+04     0.0274 lognormal1p   0.0941          ok        lomax                                                                        log1p + z-score
                  TCP_FLAGS categorical        14       0       27       27       31      0.236                                                                                                                  embedding / one-hot
           CLIENT_TCP_FLAGS categorical        14       0       25       27       31      0.236                                                                                                                  embedding / one-hot
           SERVER_TCP_FLAGS categorical        13       0       27       27       31      0.239                                                                                                                  embedding / one-hot
 FLOW_DURATION_MILLISECONDS     numeric     19793       0       31 7.24e+03 1.21e+05     0.0518 lognormal1p   0.0696          ok      weibull       weibull   0.0483 is-minimum flag + [fitted CDF (or log1p + z-score)] on the rest
                DURATION_IN     numeric     19805       0       28  7.2e+03 1.21e+05       0.19     weibull   0.0488        good neg_binomial   lognormal1p   0.0737                                 fitted CDF (or log1p + z-score)
               DURATION_OUT     numeric     19350       0       28 7.03e+03 1.21e+05      0.209 lognormal1p   0.0588          ok neg_binomial   lognormal1p   0.0749                                                 log1p + z-score
                    MIN_TTL     numeric        12       0       31      254      255     0.0115 lognormal1p    0.508        poor        gamma                                                         empirical CDF (no family fits)
                    MAX_TTL     numeric        14       0       32      255      255     0.0115 lognormal1p    0.318        poor neg_binomial                                                         empirical CDF (no family fits)
           LONGEST_FLOW_PKT     numeric      1459      28      433  1.5e+03 1.51e+03          0 lognormal1p     0.23        poor        gamma                                                         empirical CDF (no family fits)
          SHORTEST_FLOW_PKT     numeric      1152      28       52      132 1.51e+03          0      normal    0.386        poor  lognormal1p                                                         empirical CDF (no family fits)
             MIN_IP_PKT_LEN     numeric       125       0       52       76      680     0.0274      normal    0.377        poor      weibull                                                         empirical CDF (no family fits)
             MAX_IP_PKT_LEN     numeric      1459      28      433  1.5e+03 1.51e+03          0 lognormal1p     0.23        poor        gamma                                                         empirical CDF (no family fits)
    SRC_TO_DST_SECOND_BYTES     numeric    311981       0      162 2.12e+03 4.41e+03   0.000633       gamma    0.109          ok      weibull                                                        fitted CDF (or log1p + z-score)
    DST_TO_SRC_SECOND_BYTES     numeric    304585 0.00142     75.5 1.49e+03 8.71e+03          0       gamma   0.0936          ok      weibull                                                        fitted CDF (or log1p + z-score)
     RETRANSMITTED_IN_BYTES     numeric      9708       0      505 1.83e+04 1.35e+07      0.257     weibull    0.164        poor  lognormal1p   lognormal1p    0.226                                  empirical CDF (no family fits)
      RETRANSMITTED_IN_PKTS     numeric       510       0        4       35 1.01e+04      0.257 lognormal1p    0.125          ok neg_binomial   lognormal1p    0.147                                                 log1p + z-score
    RETRANSMITTED_OUT_BYTES     numeric     13637       0      833 5.44e+05 7.33e+06      0.293       gamma    0.103          ok      weibull   lognormal1p    0.169                                 fitted CDF (or log1p + z-score)
     RETRANSMITTED_OUT_PKTS     numeric       694       0        4      369 5.51e+03      0.293 lognormal1p   0.0856          ok      weibull   lognormal1p   0.0599                 is-minimum flag + [log1p + z-score] on the rest
  SRC_TO_DST_AVG_THROUGHPUT     numeric    161215      11 5.38e+05 1.15e+07  3.6e+07          0       gamma   0.0985          ok      weibull                                                        fitted CDF (or log1p + z-score)
  DST_TO_SRC_AVG_THROUGHPUT     numeric    220252       0 7.12e+05  1.6e+07 2.35e+07     0.0274       gamma   0.0864          ok neg_binomial                                                        fitted CDF (or log1p + z-score)
   NUM_PKTS_UP_TO_128_BYTES     numeric       951       0       31      370 3.84e+03     0.0146       gamma   0.0796          ok        lomax                                                        fitted CDF (or log1p + z-score)
  NUM_PKTS_128_TO_256_BYTES     numeric        97       0        0       18      298       0.74 lognormal1p   0.0635          ok neg_binomial         lomax    0.133                                                 log1p + z-score
  NUM_PKTS_256_TO_512_BYTES     numeric       251       0        0       18 2.56e+03      0.693      normal   0.0738          ok neg_binomial   lognormal1p    0.126                                                         z-score
 NUM_PKTS_512_TO_1024_BYTES     numeric       178       0        0       32      642      0.803 lognormal1p    0.059          ok neg_binomial         lomax    0.189                                                 log1p + z-score
NUM_PKTS_1024_TO_1514_BYTES     numeric      1111       0        0      704 1.75e+04      0.589 lognormal1p    0.109          ok neg_binomial   lognormal1p   0.0984                 is-minimum flag + [log1p + z-score] on the rest
             TCP_WIN_MAX_IN     numeric      6925       0 1.45e+04 6.52e+04 6.55e+04      0.256      normal    0.108          ok neg_binomial   lognormal1p    0.114                                                         z-score
            TCP_WIN_MAX_OUT     numeric      5084       0  1.3e+04  5.5e+04 6.55e+04      0.237      normal    0.163        poor neg_binomial   lognormal1p    0.187                                  empirical CDF (no family fits)
                  ICMP_TYPE categorical      1188       0 2.12e+04 6.45e+04 6.53e+04      0.258                                                                                                                  embedding / one-hot
             ICMP_IPV4_TYPE categorical       256       0       83      252      255      0.258                                                                                                                  embedding / one-hot
               DNS_QUERY_ID categorical     64196       0        0 6.12e+04 6.55e+04      0.839                                                                                                                  embedding / one-hot
             DNS_QUERY_TYPE categorical        20       0        0      255 5.59e+04      0.839                                                                                                                  embedding / one-hot
             DNS_TTL_ANSWER     numeric       102       0        0 1.07e+04 4.28e+09      0.845 lognormal1p   0.0656          ok      weibull         lomax    0.146                                                 log1p + z-score
       FTP_COMMAND_RET_CODE categorical        16       0        0      331      501      0.814                                                                                                                  embedding / one-hot
         SRC_TO_DST_IAT_MIN     numeric        84       0        0        0 6.06e+04          1 exponential 0.000433        good        gamma   lognormal1p    0.113                            divide by scale (or 1-exp(-x/scale))
         SRC_TO_DST_IAT_MAX     numeric     10958       0        5 2.87e+03 6.06e+04      0.183 lognormal1p    0.113          ok      weibull   lognormal1p   0.0991                 is-minimum flag + [log1p + z-score] on the rest
         SRC_TO_DST_IAT_AVG     numeric      1981       0        0      159 3.03e+04      0.522       gamma   0.0413        good neg_binomial         gamma    0.054                                 fitted CDF (or log1p + z-score)
      SRC_TO_DST_IAT_STDDEV     numeric      2864       0        1      348 3.03e+04      0.451       gamma   0.0355        good neg_binomial  neg_binomial    0.055                                 fitted CDF (or log1p + z-score)
         DST_TO_SRC_IAT_MIN     numeric        70       0        0        0 1.49e+03          1 exponential  0.00133        good        gamma   lognormal1p   0.0856                            divide by scale (or 1-exp(-x/scale))
         DST_TO_SRC_IAT_MAX     numeric     10604       0        6 2.72e+03 6.06e+04      0.204 lognormal1p   0.0969          ok      weibull   lognormal1p   0.0944                 is-minimum flag + [log1p + z-score] on the rest
         DST_TO_SRC_IAT_AVG     numeric      1362       0        0      172 2.02e+04      0.538       gamma   0.0517          ok neg_binomial         gamma   0.0575                                 fitted CDF (or log1p + z-score)
      DST_TO_SRC_IAT_STDDEV     numeric      2214       0        1      324 2.86e+04      0.452       gamma   0.0443        good neg_binomial         gamma   0.0622                                 fitted CDF (or log1p + z-score)
```

## NF-BoT-IoT-v3

{'numeric': 37, 'categorical': 11}

```
                    feature        kind  n_unique      min   median      p99      max  zero_frac    best_fit       ks fit_quality    runner_up tail_best_fit  tail_ks                                                       suggested
                L4_DST_PORT categorical     65536        0       80 5.51e+04 6.55e+04   0.000113                                                                                                                  embedding / one-hot
                   PROTOCOL categorical         3        1        6       17       17          0                                                                                                                  embedding / one-hot
                   L7_PROTO categorical       162        0        0        7      401      0.517                                                                                                                  embedding / one-hot
                   IN_BYTES     numeric      7738        4      336      980 1.89e+08          0      normal    0.112          ok  lognormal1p                                                                                z-score
                    IN_PKTS     numeric      1818        1        5       21 4.92e+04          0 lognormal1p    0.083          ok        lomax   lognormal1p    0.027                 is-minimum flag + [log1p + z-score] on the rest
                  OUT_BYTES     numeric      2796        0        0      164 1.97e+08      0.715 lognormal1p   0.0304        good        lomax   lognormal1p    0.139                                                 log1p + z-score
                   OUT_PKTS     numeric       696        0        0        3 3.25e+04      0.715 lognormal1p  0.00477        good        lomax   lognormal1p   0.0144                                                 log1p + z-score
                  TCP_FLAGS categorical        24        0        2       22      214      0.428                                                                                                                  embedding / one-hot
           CLIENT_TCP_FLAGS categorical        25        0        2       20      198      0.429                                                                                                                  embedding / one-hot
           SERVER_TCP_FLAGS categorical        21        0        0       20      198      0.715                                                                                                                  embedding / one-hot
 FLOW_DURATION_MILLISECONDS     numeric     54733        0 2.43e+04 5.91e+04 1.21e+05     0.0621      normal   0.0734          ok neg_binomial        normal   0.0667                         is-minimum flag + [z-score] on the rest
                DURATION_IN     numeric     51130        0 2.42e+04  5.9e+04 1.21e+05       0.12      normal   0.0949          ok neg_binomial        normal   0.0758                         is-minimum flag + [z-score] on the rest
               DURATION_OUT     numeric     31496        0        0 5.13e+04 1.21e+05      0.921      normal   0.0235        good neg_binomial        normal    0.242                                                         z-score
                    MIN_TTL     numeric        34        0       64       64      241      0.116      normal     0.27        poor      weibull        normal 0.000276                         is-minimum flag + [z-score] on the rest
                    MAX_TTL     numeric        34        0       64       64      241      0.116      normal     0.27        poor      weibull        normal 0.000243                         is-minimum flag + [z-score] on the rest
           LONGEST_FLOW_PKT     numeric       903       28       44      140 6.52e+04          0      normal    0.244        poor neg_binomial        normal    0.443                                  empirical CDF (no family fits)
          SHORTEST_FLOW_PKT     numeric        79       28       40      140      576          0      normal    0.197        poor neg_binomial   exponential    0.325                                  empirical CDF (no family fits)
             MIN_IP_PKT_LEN     numeric        44        0        0       40      455      0.715      normal     0.16        poor neg_binomial   lognormal1p   0.0843                 is-minimum flag + [log1p + z-score] on the rest
             MAX_IP_PKT_LEN     numeric       903       28       44      140 6.52e+04          0      normal    0.244        poor neg_binomial        normal    0.443                                  empirical CDF (no family fits)
    SRC_TO_DST_SECOND_BYTES     numeric     86616        0        0     13.3 7.27e+03      0.738     weibull   0.0695          ok        lomax         lomax    0.207                                 fitted CDF (or log1p + z-score)
    DST_TO_SRC_SECOND_BYTES     numeric    194097 0.000678   0.0141     14.7  2.1e+03          0       lomax    0.189        poor      weibull                                                         empirical CDF (no family fits)
     RETRANSMITTED_IN_BYTES     numeric      1745        0        0        0 9.21e+05      0.999 exponential  0.00526        good        lomax         lomax   0.0698                            divide by scale (or 1-exp(-x/scale))
      RETRANSMITTED_IN_PKTS     numeric       372        0        0        0 3.27e+03      0.999 exponential  0.00106        good        lomax   lognormal1p   0.0758                            divide by scale (or 1-exp(-x/scale))
    RETRANSMITTED_OUT_BYTES     numeric        50        0        0        0 5.74e+03      0.999 exponential   0.0055        good       normal        normal     0.25                            divide by scale (or 1-exp(-x/scale))
     RETRANSMITTED_OUT_PKTS     numeric        10        0        0        0       12      0.999 exponential 0.000696        good       normal   exponential  0.00835                            divide by scale (or 1-exp(-x/scale))
  SRC_TO_DST_AVG_THROUGHPUT     numeric     17728        5      119 1.12e+06 9.25e+07          0       lomax    0.193        poor  lognormal1p                                                         empirical CDF (no family fits)
  DST_TO_SRC_AVG_THROUGHPUT     numeric     13566        0        0  3.2e+05 2.91e+07      0.715 lognormal1p   0.0679          ok      weibull         lomax    0.193                                                 log1p + z-score
   NUM_PKTS_UP_TO_128_BYTES     numeric       592        0        2       21 9.38e+03      0.286      normal   0.0767          ok neg_binomial   exponential   0.0964                                                         z-score
  NUM_PKTS_128_TO_256_BYTES     numeric       262        0        0        7      605      0.529      normal   0.0787          ok neg_binomial        normal   0.0213                         is-minimum flag + [z-score] on the rest
  NUM_PKTS_256_TO_512_BYTES     numeric      1026        0        0        0 3.27e+03      0.995 exponential  0.00374        good        lomax   lognormal1p   0.0254                            divide by scale (or 1-exp(-x/scale))
 NUM_PKTS_512_TO_1024_BYTES     numeric      1672        0        0        0 9.92e+03      0.995 exponential  0.00652        good        lomax       poisson    0.135                            divide by scale (or 1-exp(-x/scale))
NUM_PKTS_1024_TO_1514_BYTES     numeric      1591        0        0        0 8.95e+03      0.998 exponential  0.00224        good        lomax        normal   0.0669                            divide by scale (or 1-exp(-x/scale))
             TCP_WIN_MAX_IN     numeric        84        0      512 2.92e+04 6.55e+04      0.428      normal    0.307        poor neg_binomial   lognormal1p    0.421                                  empirical CDF (no family fits)
            TCP_WIN_MAX_OUT     numeric        54        0        0 2.92e+04 4.24e+04      0.888      normal   0.0665          ok neg_binomial        normal     0.41                                                         z-score
                  ICMP_TYPE categorical       544        0        0        0 6.53e+04      0.999                                                                                                                  embedding / one-hot
             ICMP_IPV4_TYPE categorical       254        0        0        0      255      0.999                                                                                                                  embedding / one-hot
               DNS_QUERY_ID categorical      6301        0        0        0 6.55e+04          1                                                                                                                  embedding / one-hot
             DNS_QUERY_TYPE categorical         8        0        0        0       48          1                                                                                                                  embedding / one-hot
             DNS_TTL_ANSWER     numeric       735        0        0        0 4.29e+09          1 exponential 0.000142        good neg_binomial   lognormal1p    0.182                            divide by scale (or 1-exp(-x/scale))
       FTP_COMMAND_RET_CODE categorical         5        0        0        0      530          1                                                                                                                  embedding / one-hot
         SRC_TO_DST_IAT_MIN     numeric     16040        0 3.12e+03 2.05e+04 5.98e+04      0.122 exponential    0.161        poor neg_binomial         lomax   0.0974                 is-minimum flag + [log1p + z-score] on the rest
         SRC_TO_DST_IAT_MAX     numeric     28788        0 7.25e+03 2.74e+04 6.08e+04      0.121      normal   0.0891          ok neg_binomial   lognormal1p   0.0701                 is-minimum flag + [log1p + z-score] on the rest
         SRC_TO_DST_IAT_AVG     numeric     20702        0 4.86e+03 2.13e+04 5.98e+04      0.121 exponential    0.121          ok       normal   lognormal1p   0.0771                 is-minimum flag + [log1p + z-score] on the rest
      SRC_TO_DST_IAT_STDDEV     numeric     13515        0      954 1.28e+04 2.94e+04      0.161       gamma    0.147          ok neg_binomial       weibull    0.053 is-minimum flag + [fitted CDF (or log1p + z-score)] on the rest
         DST_TO_SRC_IAT_MIN     numeric     22855        0        0 2.76e+04 6.02e+04      0.923      normal    0.028        good neg_binomial        normal    0.237                                                         z-score
         DST_TO_SRC_IAT_MAX     numeric     24312        0        0 2.77e+04 6.06e+04      0.921      normal   0.0277        good neg_binomial        normal    0.227                                                         z-score
         DST_TO_SRC_IAT_AVG     numeric     24229        0        0 2.76e+04 6.02e+04      0.921      normal   0.0281        good neg_binomial        normal    0.239                                                         z-score
      DST_TO_SRC_IAT_STDDEV     numeric      7417        0        0      751 2.72e+04      0.981      normal  0.00356        good neg_binomial       weibull   0.0475                                                         z-score
```

## NF-ToN-IoT-v3

{'numeric': 37, 'categorical': 11}

```
                    feature        kind  n_unique  min   median      p99      max  zero_frac    best_fit      ks fit_quality    runner_up tail_best_fit  tail_ks                                       suggested
                L4_DST_PORT categorical     65536    0 2.05e+03 6.18e+04 6.55e+04    0.00802                                                                                                 embedding / one-hot
                   PROTOCOL categorical         3    1        6       17       17          0                                                                                                 embedding / one-hot
                   L7_PROTO categorical       129    0        7      131      401      0.308                                                                                                 embedding / one-hot
                   IN_BYTES     numeric     18402    4       67  4.8e+03 7.98e+07          0 lognormal1p   0.235        poor        lomax                                         empirical CDF (no family fits)
                    IN_PKTS     numeric      2421    1        1       11 1.22e+06          0 lognormal1p  0.0498        good      weibull   lognormal1p    0.156                                 log1p + z-score
                  OUT_BYTES     numeric     12386    0       40 3.81e+03 7.02e+07      0.428       gamma   0.179        poor neg_binomial   lognormal1p    0.286                  empirical CDF (no family fits)
                   OUT_PKTS     numeric      1128    0        1        9 1.35e+06      0.428       lomax  0.0663          ok      weibull        normal   0.0976                                 log1p + z-score
                  TCP_FLAGS categorical        26    0       17       27      219      0.165                                                                                                 embedding / one-hot
           CLIENT_TCP_FLAGS categorical        25    0       16       27      219      0.165                                                                                                 embedding / one-hot
           SERVER_TCP_FLAGS categorical        20    0        0       27       31      0.513                                                                                                 embedding / one-hot
 FLOW_DURATION_MILLISECONDS     numeric     11485    1        1 1.68e+03 1.21e+05          0       gamma  0.0215        good neg_binomial         gamma    0.076                 fitted CDF (or log1p + z-score)
                DURATION_IN     numeric     10391    0        0 1.58e+03 1.21e+05      0.786 lognormal1p  0.0396        good neg_binomial         gamma   0.0874                                 log1p + z-score
               DURATION_OUT     numeric      7767    0        0 1.52e+03 1.21e+05      0.827      normal  0.0369        good neg_binomial         gamma   0.0979                                         z-score
                    MIN_TTL     numeric       134    0        0      128      255      0.673      normal   0.189        poor neg_binomial   lognormal1p    0.497                  empirical CDF (no family fits)
                    MAX_TTL     numeric        91    0        0      128      255      0.673      normal   0.184        poor neg_binomial   lognormal1p    0.452                  empirical CDF (no family fits)
           LONGEST_FLOW_PKT     numeric      1568   28       60  1.5e+03 3.99e+03          0       lomax   0.227        poor  lognormal1p                                         empirical CDF (no family fits)
          SHORTEST_FLOW_PKT     numeric       860   28       52      393 3.99e+03          0 lognormal1p   0.261        poor        lomax                                         empirical CDF (no family fits)
             MIN_IP_PKT_LEN     numeric       151    0       40       71      651      0.428      normal   0.201        poor      weibull        normal    0.267                  empirical CDF (no family fits)
             MAX_IP_PKT_LEN     numeric      1568   28       60  1.5e+03 3.99e+03          0       lomax   0.227        poor  lognormal1p                                         empirical CDF (no family fits)
    SRC_TO_DST_SECOND_BYTES     numeric      1924    0        0      484 2.53e+04      0.719 lognormal1p  0.0292        good neg_binomial   lognormal1p   0.0524                                 log1p + z-score
    DST_TO_SRC_SECOND_BYTES     numeric      2551    0        0      211 4.43e+04      0.569     weibull  0.0296        good  lognormal1p   lognormal1p   0.0607                 fitted CDF (or log1p + z-score)
     RETRANSMITTED_IN_BYTES     numeric      2487    0        0      144 2.74e+07      0.984      normal 0.00433        good        gamma         gamma     0.19                                         z-score
      RETRANSMITTED_IN_PKTS     numeric       190    0        0        1 2.02e+04      0.984      normal 0.00177        good  lognormal1p   exponential    0.138                                         z-score
    RETRANSMITTED_OUT_BYTES     numeric      1404    0        0      105 2.12e+07       0.99      normal 0.00357        good        gamma        normal    0.237                                         z-score
     RETRANSMITTED_OUT_PKTS     numeric       134    0        0        1 1.52e+04       0.99      normal 0.00384        good neg_binomial        normal    0.148                                         z-score
  SRC_TO_DST_AVG_THROUGHPUT     numeric    248358    3 3.52e+05 3.14e+06 3.72e+08          0 exponential   0.167        poor        gamma                                         empirical CDF (no family fits)
  DST_TO_SRC_AVG_THROUGHPUT     numeric    203461    0 1.57e+04 3.08e+06 2.29e+08      0.428       gamma   0.197        poor neg_binomial         lomax    0.169   is-minimum flag + [empirical CDF] on the rest
   NUM_PKTS_UP_TO_128_BYTES     numeric     35268    0        2       24 1.36e+06     0.0549 lognormal1p   0.143          ok        lomax         lomax   0.0664 is-minimum flag + [log1p + z-score] on the rest
  NUM_PKTS_128_TO_256_BYTES     numeric      2047    0        0        2 5.06e+04      0.928      normal  0.0105        good  lognormal1p         lomax   0.0305                                         z-score
  NUM_PKTS_256_TO_512_BYTES     numeric       501    0        0        3 6.12e+04      0.859 lognormal1p 0.00536        good      weibull       weibull   0.0303                                 log1p + z-score
 NUM_PKTS_512_TO_1024_BYTES     numeric       226    0        0        1      667       0.92 lognormal1p  0.0043        good        lomax        normal   0.0128                                 log1p + z-score
NUM_PKTS_1024_TO_1514_BYTES     numeric      1158    0        0        4 4.62e+04       0.91      normal  0.0121        good  lognormal1p   lognormal1p   0.0359                                         z-score
             TCP_WIN_MAX_IN     numeric     12968    0 1.02e+03 2.92e+04 6.55e+04      0.185       gamma   0.188        poor neg_binomial   lognormal1p    0.231                  empirical CDF (no family fits)
            TCP_WIN_MAX_OUT     numeric      1939    0        0 6.55e+04 6.55e+04      0.606      normal  0.0976          ok neg_binomial   exponential    0.266                                         z-score
                  ICMP_TYPE categorical       359    0        0 1.87e+04 6.53e+04      0.976                                                                                                 embedding / one-hot
             ICMP_IPV4_TYPE categorical       256    0        0       73      255      0.976                                                                                                 embedding / one-hot
               DNS_QUERY_ID categorical     65536    0        0 5.89e+04 6.55e+04      0.846                                                                                                 embedding / one-hot
             DNS_QUERY_TYPE categorical        12    0        0       28 1.18e+04      0.846                                                                                                 embedding / one-hot
             DNS_TTL_ANSWER     numeric     12173    0        0 3.02e+03 6.05e+06      0.959 lognormal1p 0.00923        good neg_binomial   lognormal1p    0.133                                 log1p + z-score
       FTP_COMMAND_RET_CODE categorical        17    0        0        0      553      0.997                                                                                                 embedding / one-hot
         SRC_TO_DST_IAT_MIN     numeric      2838    0        0      346    6e+04      0.909 lognormal1p 0.00823        good        gamma   lognormal1p   0.0404                                 log1p + z-score
         SRC_TO_DST_IAT_MAX     numeric      8550    0        0 1.02e+03 6.08e+04      0.791 lognormal1p  0.0411        good neg_binomial         gamma    0.103                                 log1p + z-score
         SRC_TO_DST_IAT_AVG     numeric      6492    0        0      542 6.02e+04      0.802       gamma  0.0235        good neg_binomial         gamma   0.0752                 fitted CDF (or log1p + z-score)
      SRC_TO_DST_IAT_STDDEV     numeric      6426    0        0      282    3e+04      0.833 lognormal1p  0.0382        good neg_binomial         gamma    0.125                                 log1p + z-score
         DST_TO_SRC_IAT_MIN     numeric      2111    0        0       53    6e+04      0.959 lognormal1p 0.00254        good        gamma   lognormal1p   0.0371                                 log1p + z-score
         DST_TO_SRC_IAT_MAX     numeric      6340    0        0      823 6.09e+04      0.832      normal  0.0305        good neg_binomial         gamma    0.171                                         z-score
         DST_TO_SRC_IAT_AVG     numeric      4330    0        0      330    6e+04      0.842      normal  0.0275        good neg_binomial         gamma    0.126                                         z-score
      DST_TO_SRC_IAT_STDDEV     numeric      4483    0        0      264 2.98e+04      0.846      normal  0.0222        good neg_binomial   exponential    0.167                                         z-score
```

## NF-CICIDS2018-v3

{'numeric': 37, 'categorical': 10, 'constant': 1}

```
                    feature        kind  n_unique  min   median      p99      max  zero_frac    best_fit      ks fit_quality    runner_up tail_best_fit  tail_ks                                       suggested
                L4_DST_PORT categorical     63305    0       80 5.17e+04 6.55e+04    0.00156                                                                                                 embedding / one-hot
                   PROTOCOL categorical         4    1        6       17       47          0                                                                                                 embedding / one-hot
                   L7_PROTO categorical       145    0        7       92      401     0.0283                                                                                                 embedding / one-hot
                   IN_BYTES     numeric     37794   28      132 5.33e+03 1.86e+07          0 lognormal1p   0.191        poor        lomax                                         empirical CDF (no family fits)
                    IN_PKTS     numeric      5751    1        2       42  3.1e+05          0      normal   0.117          ok  lognormal1p   lognormal1p   0.0723 is-minimum flag + [log1p + z-score] on the rest
                  OUT_BYTES     numeric    119275    0      182 3.25e+04 1.66e+08      0.093 lognormal1p   0.108          ok        lomax   lognormal1p    0.138                                 log1p + z-score
                   OUT_PKTS     numeric      5016    0        2       58 1.23e+05      0.093     weibull   0.126          ok        lomax   lognormal1p    0.103 is-minimum flag + [log1p + z-score] on the rest
                  TCP_FLAGS categorical        52    0       22      223      223      0.393                                                                                                 embedding / one-hot
           CLIENT_TCP_FLAGS categorical        50    0       20      223      223      0.393                                                                                                 embedding / one-hot
           SERVER_TCP_FLAGS categorical        42    0       17       90      223      0.478                                                                                                 embedding / one-hot
 FLOW_DURATION_MILLISECONDS     numeric    118875    1       32  1.2e+05 1.21e+05          0       gamma  0.0561          ok neg_binomial   lognormal1p   0.0728                 fitted CDF (or log1p + z-score)
                DURATION_IN     numeric    118843    0       22  1.2e+05 1.21e+05       0.44       gamma  0.0584          ok neg_binomial   lognormal1p   0.0717                 fitted CDF (or log1p + z-score)
               DURATION_OUT     numeric    115439    0        0 1.19e+05 1.21e+05      0.536       gamma  0.0845          ok neg_binomial   lognormal1p   0.0815 is-minimum flag + [log1p + z-score] on the rest
                    MIN_TTL     numeric       166    0      100      128      255      0.411      normal   0.262        poor neg_binomial        normal     0.28                  empirical CDF (no family fits)
                    MAX_TTL     numeric       164    0      100      128      255      0.411      normal   0.262        poor neg_binomial        normal    0.278                  empirical CDF (no family fits)
           LONGEST_FLOW_PKT     numeric      1545   28      166  1.5e+03 6.52e+04          0 lognormal1p   0.178        poor      weibull                                         empirical CDF (no family fits)
          SHORTEST_FLOW_PKT     numeric       390   28       40      106  1.5e+03          0      normal   0.304        poor  lognormal1p                                         empirical CDF (no family fits)
             MIN_IP_PKT_LEN     numeric        91    0       40       96      330      0.093      normal   0.226        poor      weibull        normal    0.288                  empirical CDF (no family fits)
             MAX_IP_PKT_LEN     numeric      1545   28      166  1.5e+03 6.52e+04          0 lognormal1p   0.178        poor      weibull                                         empirical CDF (no family fits)
    SRC_TO_DST_SECOND_BYTES     numeric      2516    0        0      382 4.69e+04      0.556     weibull  0.0393        good        gamma         gamma   0.0499                 fitted CDF (or log1p + z-score)
    DST_TO_SRC_SECOND_BYTES     numeric       320    0        0      153 2.02e+03      0.661 lognormal1p  0.0389        good        gamma         gamma   0.0961                                 log1p + z-score
     RETRANSMITTED_IN_BYTES     numeric      4683    0        0      451 3.66e+05       0.92      normal  0.0198        good neg_binomial   exponential    0.198                                         z-score
      RETRANSMITTED_IN_PKTS     numeric        75    0        0       11      264       0.92      normal  0.0163        good neg_binomial        normal    0.192                                         z-score
    RETRANSMITTED_OUT_BYTES     numeric      4378    0        0 1.21e+03 1.22e+07      0.968      normal  0.0101        good neg_binomial   lognormal1p    0.144                                         z-score
     RETRANSMITTED_OUT_PKTS     numeric       331    0        0        2 8.19e+03      0.968      normal 0.00691        good  lognormal1p   lognormal1p  0.00882                                         z-score
  SRC_TO_DST_AVG_THROUGHPUT     numeric     81004    5 3.88e+04 1.11e+06 1.96e+07          0       gamma   0.135          ok neg_binomial                                        fitted CDF (or log1p + z-score)
  DST_TO_SRC_AVG_THROUGHPUT     numeric    164294    0 1.98e+04 2.29e+06 3.75e+08      0.093 lognormal1p   0.109          ok neg_binomial   lognormal1p    0.145                                 log1p + z-score
   NUM_PKTS_UP_TO_128_BYTES     numeric      5825    0        4       54  3.1e+05    0.00647       lomax    0.12          ok  lognormal1p                                                        log1p + z-score
  NUM_PKTS_128_TO_256_BYTES     numeric       196    0        0        7 1.81e+03      0.522 lognormal1p  0.0465        good neg_binomial         lomax   0.0138                                 log1p + z-score
  NUM_PKTS_256_TO_512_BYTES     numeric       341    0        0        7 1.69e+03      0.649       lomax 0.00999        good      weibull       weibull    0.014                                 log1p + z-score
 NUM_PKTS_512_TO_1024_BYTES     numeric       256    0        0        5 1.84e+03      0.672       lomax  0.0206        good      weibull       weibull   0.0122                                 log1p + z-score
NUM_PKTS_1024_TO_1514_BYTES     numeric      4691    0        0       19  1.1e+05      0.752       lomax 0.00928        good      weibull         lomax   0.0206                                 log1p + z-score
             TCP_WIN_MAX_IN     numeric     46994    0 1.02e+03 6.55e+04 6.55e+04      0.432      normal   0.216        poor neg_binomial         gamma    0.283                  empirical CDF (no family fits)
            TCP_WIN_MAX_OUT     numeric     14363    0        0 6.45e+04 6.55e+04       0.51      normal   0.105          ok neg_binomial        normal    0.231                                         z-score
                  ICMP_TYPE categorical       282    0        0 5.25e+04 6.53e+04      0.919                                                                                                 embedding / one-hot
             ICMP_IPV4_TYPE categorical       256    0        0      205      255      0.919                                                                                                 embedding / one-hot
               DNS_QUERY_ID categorical     65536    0        0 6.38e+04 6.55e+04       0.62                                                                                                 embedding / one-hot
             DNS_QUERY_TYPE categorical         8    0        0       28      255       0.62                                                                                                 embedding / one-hot
             DNS_TTL_ANSWER     numeric        77    0        0       60  3.6e+06      0.623      normal   0.108          ok neg_binomial        normal    0.183                                         z-score
       FTP_COMMAND_RET_CODE    constant         1    0        0        0        0          1                                                                                                                drop
         SRC_TO_DST_IAT_MIN     numeric     19804    0        0 1.54e+03 6.09e+04      0.753 lognormal1p  0.0508          ok neg_binomial   lognormal1p   0.0964                                 log1p + z-score
         SRC_TO_DST_IAT_MAX     numeric     58728    0       25 5.89e+04  6.1e+04      0.412       gamma  0.0683          ok neg_binomial   lognormal1p    0.117                 fitted CDF (or log1p + z-score)
         SRC_TO_DST_IAT_AVG     numeric     30459    0       16 1.08e+04 6.09e+04      0.426       gamma  0.0641          ok neg_binomial   lognormal1p   0.0649                 fitted CDF (or log1p + z-score)
      SRC_TO_DST_IAT_STDDEV     numeric     28789    0        0 2.17e+04 3.04e+04      0.521       gamma  0.0795          ok neg_binomial   lognormal1p    0.112                 fitted CDF (or log1p + z-score)
         DST_TO_SRC_IAT_MIN     numeric     25162    0        0 5.43e+03 6.09e+04      0.753 lognormal1p  0.0733          ok neg_binomial         lomax    0.122                                 log1p + z-score
         DST_TO_SRC_IAT_MAX     numeric     51588    0        0  5.9e+04 6.09e+04       0.51       gamma  0.0928          ok neg_binomial       weibull    0.109                 fitted CDF (or log1p + z-score)
         DST_TO_SRC_IAT_AVG     numeric     35814    0        0  1.5e+04 6.09e+04      0.523       gamma  0.0884          ok neg_binomial   lognormal1p    0.107                 fitted CDF (or log1p + z-score)
      DST_TO_SRC_IAT_STDDEV     numeric     29149    0        0 2.18e+04 3.03e+04       0.57       gamma  0.0877          ok neg_binomial       weibull    0.105                 fitted CDF (or log1p + z-score)
```
