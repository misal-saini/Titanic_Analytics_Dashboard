import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df=pd.read_csv("data/titanic.csv")

fig, ax=plt.subplots(3,2, figsize=(10,6))

#1st Graph(Bar-Graph)
with plt.style.context('Solarize_Light2'):

    gender=["male","female"]
    width = 0.4

    x=np.arange(len(gender))
    result=df.groupby(["Sex","Survived"]).size().unstack().rename(columns={0:"Died",1:"Survived"})

    survived=[result.loc["male","Survived"], result.loc["female","Survived"]]
    died=[result.loc["male","Died"], result.loc["female","Died"]]

    ax[0,0].bar(x-width/2, survived, label="Survived", width=width, color="Green", edgecolor="black")
    ax[0,0].bar(x+width/2, died, label="Died", width=width, color="Red", edgecolor="black")

    ax[0,0].set_xlabel("Gender")
    ax[0,0].set_ylabel("Related-Number")

    ax[0,0].set_xticks(x, gender)
    ax[0,0].grid(True)

    ax[0,0].set_title("Survival Rates by Gender")
    ax[0,0].legend()

#2nd Graph(Pie-Chart)
with plt.style.context('ggplot'):

    classes=pd.Series(df["Pclass"]).value_counts().rename(index={3:"3rd Class",1:"1st Class",2:"2nd Class"})
    colors = ["Pink", "Red", "Green"]
    explode = [0.2, 0, 0]
    on_board_classes=classes.index.tolist()
    passengers=classes.values.tolist()

    ax[0,1].pie(passengers, labels=on_board_classes, autopct="%1.1f%%", colors=colors, explode=explode, startangle=90)

    ax[0,1].axis("equal")
    ax[0,1].set_title("No of Passengers by class")

#3rd Graph (Bar Graph)
with plt.style.context('ggplot'):

    population = df["Sex"].value_counts()
    gender = population.index.tolist()
    counts = population.values.tolist()

    bars = ax[1,0].bar(
        gender,
        counts,
        color=["steelblue", "hotpink"],
        edgecolor="black",
        width=0.5
    )

    ax[1,0].set_title("Passengers by Gender")
    ax[1,0].set_xlabel("Gender")
    ax[1,0].set_ylabel("Number of Passengers")
    ax[1,0].grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        ax[1,0].text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 5,
            int(bar.get_height()),
            ha="center",
            fontsize=9
        )

#4th Graph(Histogram)
with plt.style.context('_classic_test_patch'):

    df["Age"]=df["Age"].fillna(
        df.groupby("Sex")["Age"].transform("mean")
    )

    max_age = round(df["Age"].max())
    F=df.loc[df["Sex"] == 'female', "Age"]
    M=df.loc[df["Sex"] == 'male', "Age"].to_list()

    ax[1,1].hist(F, bins=range(0,max_age+5,5), alpha=0.9,edgecolor="black", color="orange", label="Female-Age")
    ax[1,1].hist(M, bins=range(0,max_age+5,5), alpha=0.6, edgecolor="black", color="green", label="Male-Age")

    ax[1,1].set_title("Distribution of Age")
    ax[1,1].set_xlabel("Age")
    ax[1,1].set_ylabel("Frequency")
    ax[1,1].legend(loc='best')
    ax[1,1].grid(True)

#5th Graph(Scatter-Plot)
with plt.style.context('ggplot'):

    df1=df.groupby("Pclass")["Fare"].mean().sort_values(ascending=True)
    x_axis=["3rd class", "2nd class", "1st class"]
    y_axis=df1.values.tolist()
    pos=[0,0,-25]

    ax[2,0].set_ylim(0,100)

    ax[2,0].scatter(x_axis, y_axis, marker='*', s=200, color="Blue")

    ax[2, 0].tick_params(axis="x", rotation=45)
    ax[2,0].set_xlabel("Classes")
    ax[2,0].set_ylabel("Fare")
    ax[2,0].grid(True)
    ax[2,0].set_title("Average Fare by Passenger class")

    for i in range(3):
        ax[2,0].text(
            i,
            y_axis[i]+pos[i]+5,
            int(y_axis[i]),
            ha='center',
            fontsize=12
        )

#6th Graph(Color-Map)
with plt.style.context('fivethirtyeight'):

    data=df.corr(numeric_only=True)

    im=ax[2,1].imshow(
        data,
        cmap='rainbow'
    )

    fig.colorbar(im, ax=ax[2,1])

    ax[2, 1].set_xticks(range(len(data.columns)))
    ax[2, 1].set_xticklabels(data.columns, rotation=90)
    ax[2, 1].set_yticks(range(len(data.columns)))
    ax[2, 1].set_yticklabels(data.columns)
    ax[2,1].set_title("Correlation Matrix")


plt.tight_layout()

plt.show()