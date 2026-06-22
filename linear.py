#اضافه کردن کتابخانه ها
import pandas as pd
import numpy as np
from sklearn import linear_model

#خواندن دیتاست
df = pd.read_csv("tehranHouses.csv")

#دیتا کیلینینگ و اصلاح missing value
df = df.dropna(subset=["Address"])
df.Area = pd.to_numeric(df.Area, errors="coerce")
df = df.dropna(subset=["Area"])
df = df[(df.Area > 20) & (df.Area < 1000)]
df.Parking = df.Parking.astype(int)
df.Warehouse = df.Warehouse.astype(int)
df.Elevator = df.Elevator.astype(int)
counts = df['Address'].value_counts()
rare_addresses = counts[counts < 10].index
df.loc[df['Address'].isin(rare_addresses), 'Address'] = 'Other'
df = pd.get_dummies(df, columns=["Address"], drop_first=True)

#آپدیت ایندکس ها
df = df.reset_index(drop=True)

#مشخص کردن مقدار و فرمت متغیر های مستقل و وابسته
x = df.drop(columns=["Price", "Price(USD)"])
y = np.asanyarray(df["Price"])

#افراز دیتاست
msk = np.random.rand(len(df)) < 0.8
x_train = x[msk]
y_train = y[msk]
x_test = x[~msk]
y_test = y[~msk]

#آموزش مدل
regr=linear_model.LinearRegression()
regr.fit(x_train, y_train)

#تست مدل
y_hat = regr.predict(x_test)

#نمایش a , b پیدا شده برای فرمول خطی و میزان دقت و خطای مدل
print("coefficient:", regr.coef_)
print("intercept:", regr.intercept_)
print("MSE: %.2f" % np.mean((y_hat - y_test) **2))
print("variance score: %.2f" % regr.score(x_test ,y_test))