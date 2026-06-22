#اضافه کردن کتابخانه ها
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from scipy.optimize import curve_fit

#خواندن دیتاست
df = pd.read_csv("tehranHouses.csv")

#دیتا کیلینینگ و اصلاح missing value
df = df.dropna(subset=["Area"])
df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
df = df.dropna(subset=["Area"])
df = df[(df["Area"] > 20) & (df["Area"] < 1000)]
df["Parking"] = df["Parking"].astype(int)
df["Warehouse"] = df["Warehouse"].astype(int)
df["Elevator"] = df["Elevator"].astype(int)
df = df[df["Price"] < df["Price"].quantile(0.98)]

#اسکیل کردن مقدار ویژگی آدرس
address_price = df.groupby("Address")["Price"].mean()
df["Address_encoded"] = df["Address"].map(address_price)
df = df.dropna(subset=["Address_encoded"])
df = df[df["Address_encoded"] > 0]

#آپدیت ایندکس ها
df = df.reset_index(drop=True)

#افزودن ویژگی های مستقل
x1 = df["Area"].values
x2 = df["Room"].values
x3 = df["Address_encoded"].values
x4 = df["Parking"].values
x5 = df["Warehouse"].values
x6 = df["Elevator"].values

#چون پراکندگی قیمت ها زیاد بود از تبدیل لگاریتمی استفاده کردم تا مدل پایدارتر بشه
y = np.log(df["Price"].values)

#افراز دیتاست
msk = np.random.rand(len(df)) < 0.8
x1_train = x1[msk]
x2_train = x2[msk]
x3_train = x3[msk]
x4_train = x4[msk]
x5_train = x5[msk]
x6_train = x6[msk]
x1_test = x1[~msk]
x2_test = x2[~msk]
x3_test = x3[~msk]
x4_test = x4[~msk]
x5_test = x5[~msk]
x6_test = x6[~msk]
y_train = y[msk]
y_test = y[~msk]

#تعریف مدل غیر خطی برای پیش بینی قیمت
def model(X, a, b, c, d, e, f, g):

    area, room, address, parking, warehouse, elevator = X
    #فرمول
    return (
        a * np.log(area)
        + b * room
        + c * np.log(address)
        + d * parking
        + e * warehouse
        + f * elevator
        + g
    )
#پیدا کردن بهترین پارامتر های مدل با curve_fit
params, cov = curve_fit(
    model,
    (x1_train, x2_train, x3_train, x4_train, x5_train, x6_train),
    y_train,
    p0=[1,1,1,1,1,1,1],
    maxfev=50000
)

#تست مدل
y_hat_log = model(
    (x1_test, x2_test, x3_test, x4_test, x5_test, x6_test),
    *params
)

#برگرداندن قیمت‌ ها از حالت لگاریتمی به مقدار واقعی
y_hat = np.exp(y_hat_log)
y_test_real = np.exp(y_test)

#نمایش پارامتر ها، خطا و دقت مدل
print("Number of samples:", len(df))
print("Parameters:", params)
print("MSE: %.2f" % mean_squared_error(y_test_real, y_hat))
print("R2-score: %.2f" % r2_score(y_test_real, y_hat))

#رسم قیمت واقعی روی نمودار
plt.scatter(x1_test, y_test_real, color='blue', label='Real')

#رسم قیمت پیش بینی شده روی نمودار
plt.scatter(x1_test, y_hat, color='red', label='Predicted')

#نمایش نمودار
plt.xlabel("Area")
plt.ylabel("Price")
plt.show()