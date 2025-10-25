from django.urls import path
from . import views # Import views from the current app directory

urlpatterns = [
    path('', views.index, name='index'),        # Route for the main page '/'
    path('predict/', views.predict, name='predict'), # Route for '/predict/'
]
