#اضافه کردن کتابخانه ها
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import StandardScaler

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
x_test = x[~msk]
y_train = y[msk]
y_test = y[~msk]

#نرمالیزه کردن به روش استاندارد سازی
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)
x_train_scaled = pd.DataFrame(
    x_train_scaled,
    columns=x_train.columns
)
x_test_scaled = pd.DataFrame(
    x_test_scaled,
    columns=x_test.columns
)

#ساخت ویژگی‌ های پولینومال درجه ۲ برای متراژ و اتاق
poly = PolynomialFeatures(degree=2, include_bias=False)
x_train_poly = poly.fit_transform(x_train_scaled[["Area" , "Room"]])
x_test_poly = poly.transform(x_test_scaled[["Area" , "Room"]])

# آموزش مدل خطی روی ویژگی‌ های پولینومال
clf = linear_model.LinearRegression()
clf.fit(x_train_poly, y_train)

#تست مدل 
y_hat = clf.predict(x_test_poly)

#خروجی ها و نتایج
print("Number of samples:", len(df))
print('coefficients:',clf.coef_)
print('intercept:',clf.intercept_)
print("MSE: %.2f" % np.mean((y_hat - y_test) **2))
print('variance score: %.2f' % clf.score(x_test_poly ,y_test))
plt.scatter(x_test_scaled["Area"], y_test, color='blue')
plt.scatter(x_test_scaled["Area"], y_hat, color='red')
plt.xlabel("Area")
plt.ylabel("Price")
plt.show()